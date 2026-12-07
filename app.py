import streamlit as st
import numpy as np
import pandas as pd
import joblib
import warnings
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go

warnings.filterwarnings("ignore")

# Page Configuration
st.set_page_config(
    page_title="Student Performance Prediction System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Modern Glassmorphism Aesthetic
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Background styling */
    .stApp {
        background: linear-gradient(135deg, #0b0f19 0%, #111827 50%, #0f172a 100%);
        color: #f8fafc;
    }

    /* Glassmorphism Card Container (applied to bordered st.container blocks) */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(30, 41, 59, 0.65);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 20px !important;
        padding: 20px !important;
        margin-bottom: 20px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }

    [data-testid="stVerticalBlockBorderWrapper"]:hover {
        border-color: rgba(99, 102, 241, 0.35) !important;
        box-shadow: 0 14px 40px rgba(99, 102, 241, 0.15);
    }

    /* Hero Score Display Card */
    .score-hero {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.15) 0%, rgba(139, 92, 246, 0.2) 100%);
        border: 1px solid rgba(139, 92, 246, 0.4);
        border-radius: 24px;
        padding: 32px 24px;
        text-align: center;
        box-shadow: 0 12px 35px rgba(99, 102, 241, 0.2);
        position: relative;
        overflow: hidden;
    }

    .score-number {
        font-size: 3.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #60a5fa 0%, #a78bfa 50%, #f472b6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.1;
        margin: 10px 0;
    }

    /* Grade Badges */
    .grade-badge {
        display: inline-block;
        padding: 6px 18px;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 1rem;
        letter-spacing: 0.5px;
        text-transform: uppercase;
        margin-top: 6px;
    }

    .grade-aplus { background: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid rgba(52, 211, 153, 0.4); }
    .grade-a     { background: rgba(59, 130, 246, 0.2); color: #60a5fa; border: 1px solid rgba(96, 165, 250, 0.4); }
    .grade-b     { background: rgba(6, 182, 212, 0.2);  color: #22d3ee; border: 1px solid rgba(34, 211, 238, 0.4); }
    .grade-c     { background: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid rgba(251, 191, 36, 0.4); }
    .grade-d     { background: rgba(249, 115, 22, 0.2); color: #fb923c; border: 1px solid rgba(251, 146, 60, 0.4); }
    .grade-f     { background: rgba(239, 68, 68, 0.2);  color: #f87171; border: 1px solid rgba(248, 113, 113, 0.4); }

    /* Custom Metric Pill */
    .metric-pill {
        background: rgba(15, 23, 42, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 14px 18px;
        text-align: center;
    }
    
    .metric-pill-title {
        font-size: 0.82rem;
        color: #94a3b8;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .metric-pill-val {
        font-size: 1.5rem;
        font-weight: 700;
        color: #f8fafc;
        margin-top: 4px;
    }

    /* Section Headers */
    .section-title {
        font-size: 1.35rem;
        font-weight: 700;
        color: #f1f5f9;
        margin-bottom: 16px;
        display: flex;
        align-items: center;
        gap: 10px;
    }

    /* Action Tip Box */
    .tip-box {
        background: rgba(99, 102, 241, 0.1);
        border-left: 4px solid #6366f1;
        border-radius: 0 12px 12px 0;
        padding: 12px 16px;
        margin-bottom: 10px;
        font-size: 0.93rem;
        color: #e2e8f0;
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(15, 23, 42, 0.6);
        padding: 6px;
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.08);
    }

    .stTabs [data-baseweb="tab"] {
        height: 44px;
        border-radius: 12px;
        color: #94a3b8;
        font-weight: 600;
        font-size: 0.95rem;
        padding: 0 20px;
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%) !important;
        color: #ffffff !important;
        box-shadow: 0 4px 15px rgba(79, 70, 229, 0.4);
    }
</style>
""", unsafe_allow_html=True)

# Helper Functions
BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_model():
    model_path = BASE_DIR / "best_model.pkl" if (BASE_DIR / "best_model.pkl").exists() else BASE_DIR / "models" / "best_model.pkl"
    if not model_path.exists():
        st.error("Model file not found!")
        st.stop()
    return joblib.load(model_path)

@st.cache_data
def load_dataset():
    data_path = BASE_DIR / "classmate_data.csv"
    if not data_path.exists():
        data_path = BASE_DIR / "classmates_data.csv"
    if data_path.exists():
        df = pd.read_csv(data_path)
        return df
    return None

model = load_model()
df_class = load_dataset()
IS_LINEAR_MODEL = hasattr(model, "coef_") and hasattr(model, "intercept_")
MODEL_NAME = type(model).__name__

FEATURE_COLS = [
    'Attendance (%)',
    'Daily Study Hours',
    'Daily Screen Time (Hours)',
    'Daily Sleep (Hours)',
    'Daily Exercise (Hours)',
]

def predict_clamped(df_row):
    raw = float(model.predict(df_row)[0])
    return raw, max(0.0, min(100.0, raw))

def get_class_averages():
    if df_class is not None:
        return (
            float(df_class['Attendance (%)'].mean()),
            float(df_class['Daily Study Hours'].mean()),
            float(df_class['Daily Screen Time (Hours)'].mean()),
            float(df_class['Daily Sleep (Hours)'].mean()),
            float(df_class['Daily Exercise (Hours)'].mean()),
        )
    return (81.3, 3.5, 6.0, 7.1, 1.0)

def get_grade_info(score):
    if score >= 90: return "A+", "grade-aplus", "🌟 Superior Mastery"
    elif score >= 80: return "A", "grade-a", "✨ Excellent Performance"
    elif score >= 70: return "B", "grade-b", "👍 Good Standing"
    elif score >= 60: return "C", "grade-c", "📈 Passing / Needs Push"
    elif score >= 50: return "D", "grade-d", "⚠️ Borderline Risk"
    else: return "F", "grade-f", "🚨 At Risk - Intervention Needed"

def calculate_habit_contributions(att, study, screen, sleep, exercise):
    if IS_LINEAR_MODEL:
        coefs = model.coef_
        intercept = float(model.intercept_)
        return {
            'Baseline (Class Base)': intercept,
            'Attendance (%)': att * float(coefs[0]),
            'Daily Study Hours': study * float(coefs[1]),
            'Daily Screen Time': screen * float(coefs[2]),
            'Daily Sleep Hours': sleep * float(coefs[3]),
            'Daily Exercise Hours': exercise * float(coefs[4]),
        }

    # Model-agnostic sequential attribution from class-average baseline
    avg_att, avg_study, avg_screen, avg_sleep, avg_ex = get_class_averages()
    cur = {
        'Attendance (%)': avg_att,
        'Daily Study Hours': avg_study,
        'Daily Screen Time (Hours)': avg_screen,
        'Daily Sleep (Hours)': avg_sleep,
        'Daily Exercise (Hours)': avg_ex,
    }
    base_pred = float(model.predict(pd.DataFrame([cur]))[0])
    prev = base_pred
    steps = {'Baseline (Class Avg)': base_pred}
    target_map = [
        ('Attendance (%)', 'Attendance (%)', att),
        ('Daily Study Hours', 'Daily Study Hours', study),
        ('Daily Sleep Hours', 'Daily Sleep (Hours)', sleep),
        ('Daily Exercise Hours', 'Daily Exercise (Hours)', exercise),
        ('Daily Screen Time', 'Daily Screen Time (Hours)', screen),
    ]
    for label, col, val in target_map:
        cur[col] = val
        new_pred = float(model.predict(pd.DataFrame([cur]))[0])
        steps[label] = new_pred - prev
        prev = new_pred
    return steps

def normalize_radar_values(att, study, screen, sleep, exercise):
    """Normalize habit metrics onto a [0, 10] scale matching slider bounds."""
    return [
        max(0.0, min(10.0, (att / 100.0) * 10.0)),
        max(0.0, min(10.0, (study / 14.0) * 10.0)),
        max(0.0, min(10.0, ((16.0 - screen) / 16.0) * 10.0)),
        max(0.0, min(10.0, (sleep / 12.0) * 10.0)),
        max(0.0, min(10.0, (exercise / 5.0) * 10.0)),
    ]

def format_class_rank(percentile_val):
    if percentile_val is None:
        return "N/A"
    if percentile_val <= 0.0:
        return "Top 100%"
    return f"Top {max(1, round(100.0 - percentile_val))}%"

# App Header
col_h1, col_h2 = st.columns([3, 1])
with col_h1:
    st.markdown("""
        <div style="margin-bottom: 20px;">
            <h1 style="font-size: 2.3rem; font-weight: 800; margin: 0; background: linear-gradient(135deg, #ffffff 0%, #cbd5e1 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
                🎓 Student Performance Prediction System
            </h1>
            <p style="color: #94a3b8; font-size: 1.05rem; margin-top: 6px;">
                Interactive AI forecast model trained on classmate performance data. Simulate habits & discover your optimal study balance.
            </p>
        </div>
    """, unsafe_allow_html=True)

# Sidebar Preset & Model Info
st.sidebar.markdown("### ⚡ Quick Habit Presets")
st.sidebar.caption("Select a student profile to populate habits instantly:")

preset = st.sidebar.radio(
    "Choose Preset:",
    ["Custom Setup", "🌟 Top Scholar", "🎮 Heavy Gamer", "🏃 Balanced Athlete", "⚡ Late-Night Crammer"],
    index=0
)

# Preset default values
defaults = {
    "Attendance (%)": 85.0,
    "Daily Study Hours": 2.5,
    "Daily Screen Time (Hours)": 4.0,
    "Daily Sleep (Hours)": 7.0,
    "Daily Exercise (Hours)": 1.0
}

if preset == "🌟 Top Scholar":
    defaults = {"Attendance (%)": 95.0, "Daily Study Hours": 6.0, "Daily Screen Time (Hours)": 2.0, "Daily Sleep (Hours)": 8.0, "Daily Exercise (Hours)": 2.0}
elif preset == "🎮 Heavy Gamer":
    defaults = {"Attendance (%)": 72.0, "Daily Study Hours": 1.0, "Daily Screen Time (Hours)": 9.5, "Daily Sleep (Hours)": 5.0, "Daily Exercise (Hours)": 0.5}
elif preset == "🏃 Balanced Athlete":
    defaults = {"Attendance (%)": 90.0, "Daily Study Hours": 3.5, "Daily Screen Time (Hours)": 3.0, "Daily Sleep (Hours)": 7.5, "Daily Exercise (Hours)": 2.5}
elif preset == "⚡ Late-Night Crammer":
    defaults = {"Attendance (%)": 78.0, "Daily Study Hours": 7.0, "Daily Screen Time (Hours)": 8.0, "Daily Sleep (Hours)": 4.5, "Daily Exercise (Hours)": 0.0}

st.sidebar.markdown("---")
feature_names = ['Attendance (%)', 'Daily Study Hours', 'Daily Screen Time', 'Daily Sleep', 'Daily Exercise']
if IS_LINEAR_MODEL:
    st.sidebar.markdown("### 📊 Model Coefficient Weights")
    st.sidebar.caption("How each habit mathematically shifts your predicted score:")
    for fname, coef in zip(feature_names, model.coef_):
        sign = "+" if coef > 0 else ""
        color = "#34d399" if coef > 0 else "#f87171"
        st.sidebar.markdown(f"**{fname}**: <span style='color:{color}; font-weight:700;'>{sign}{coef:.3f}%</span> / unit", unsafe_allow_html=True)
elif hasattr(model, "feature_importances_"):
    st.sidebar.markdown("### 📊 Model Feature Importances")
    st.sidebar.caption(f"Active model: **{MODEL_NAME}** — relative influence on predictions:")
    ranked = sorted(zip(feature_names, model.feature_importances_), key=lambda x: x[1], reverse=True)
    for fname, imp in ranked:
        st.sidebar.markdown(f"**{fname}**: <span style='color:#60a5fa; font-weight:700;'>{imp * 100:.1f}%</span>", unsafe_allow_html=True)
else:
    st.sidebar.markdown(f"### 🤖 Active Model: `{MODEL_NAME}`")

# Main Navigation Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "🔮 Predictor & Simulator", 
    "🎯 Goal Planner", 
    "📊 Class Benchmark Analytics", 
    "⚖️ Side-by-Side Comparison"
])

# ==========================================
# TAB 1: PREDICTOR & SIMULATOR
# ==========================================
with tab1:
    col_input, col_results = st.columns([1.1, 1.3], gap="large")

    with col_input:
        with st.container(border=True):
            st.markdown('<div class="section-title">⚙️ Configure Your Daily Habits</div>', unsafe_allow_html=True)

            attendance = st.slider(
                "🏫 Current Attendance Rate (%)",
                min_value=50.0, max_value=100.0,
                value=float(defaults["Attendance (%)"]), step=1.0,
                help="Your percentage of classes attended so far."
            )

            study_hours = st.slider(
                "📚 Daily Study Hours",
                min_value=0.0, max_value=14.0,
                value=float(defaults["Daily Study Hours"]), step=0.5,
                help="Average hours spent reviewing course material per day."
            )

            screen_time = st.slider(
                "📱 Daily Screen Time (Hours)",
                min_value=0.0, max_value=16.0,
                value=float(defaults["Daily Screen Time (Hours)"]), step=0.5,
                help="Hours spent on entertainment/gaming/social media daily."
            )

            sleep_hours = st.slider(
                "😴 Daily Sleep Hours",
                min_value=3.0, max_value=12.0,
                value=float(defaults["Daily Sleep (Hours)"]), step=0.5,
                help="Average night sleep duration."
            )

            exercise_hours = st.slider(
                "🏃 Daily Exercise Hours",
                min_value=0.0, max_value=5.0,
                value=float(defaults["Daily Exercise (Hours)"]), step=0.5,
                help="Daily physical activity, gym, or workouts."
            )

            total_daily_hours = study_hours + screen_time + sleep_hours + exercise_hours
            if total_daily_hours > 24.0:
                st.warning(
                    f"⏰ Your selected daily activities total **{total_daily_hours:.1f} hrs/day**, "
                    "which exceeds 24 hours. Consider balancing your schedule."
                )

    # Compute prediction
    input_df = pd.DataFrame([{
        'Attendance (%)': attendance,
        'Daily Study Hours': study_hours,
        'Daily Screen Time (Hours)': screen_time,
        'Daily Sleep (Hours)': sleep_hours,
        'Daily Exercise (Hours)': exercise_hours
    }])

    raw_prediction = float(model.predict(input_df)[0])
    prediction = max(0.0, min(100.0, raw_prediction))
    grade, grade_cls, grade_desc = get_grade_info(prediction)

    # Calculate Percentile if dataset available
    percentile = None
    if df_class is not None and 'Final Exam Score (%)' in df_class.columns:
        percentile = (df_class['Final Exam Score (%)'] <= prediction).mean() * 100

    with col_results:
        st.markdown('<div class="score-hero">', unsafe_allow_html=True)
        st.markdown('<div style="font-size: 0.9rem; font-weight: 600; color: #a78bfa; text-transform: uppercase; letter-spacing: 1px;">Predicted Exam Score</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="score-number">{prediction:.1f}%</div>', unsafe_allow_html=True)
        st.markdown(f'<span class="grade-badge {grade_cls}">Grade {grade} &bull; {grade_desc}</span>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

        # Quick Stats Row
        zero_screen_df = input_df.copy()
        zero_screen_df['Daily Screen Time (Hours)'] = 0.0
        _, zero_screen_score = predict_clamped(zero_screen_df)
        screen_impact = prediction - zero_screen_score
        screen_color = "#f87171" if screen_impact < 0 else ("#34d399" if screen_impact > 0 else "#94a3b8")

        mcol1, mcol2, mcol3 = st.columns(3)
        with mcol1:
            st.markdown(f"""
                <div class="metric-pill">
                    <div class="metric-pill-title">Class Rank</div>
                    <div class="metric-pill-val">{format_class_rank(percentile)}</div>
                </div>
            """, unsafe_allow_html=True)
        with mcol2:
            st.markdown(f"""
                <div class="metric-pill">
                    <div class="metric-pill-title">Habit Efficiency</div>
                    <div class="metric-pill-val">{(prediction/100*10):.1f} / 10</div>
                </div>
            """, unsafe_allow_html=True)
        with mcol3:
            st.markdown(f"""
                <div class="metric-pill">
                    <div class="metric-pill-title">Screen Impact</div>
                    <div class="metric-pill-val" style="color: {screen_color};">{screen_impact:+.1f}%</div>
                </div>
            """, unsafe_allow_html=True)

        st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

        # Interactive Waterfall Contribution Breakdown Chart
        contribs = calculate_habit_contributions(attendance, study_hours, screen_time, sleep_hours, exercise_hours)
        base_label = "Baseline (Class Base)" if IS_LINEAR_MODEL else "Baseline (Class Avg)"
        base_val = contribs[base_label]
        
        waterfall_df = pd.DataFrame([
            {"Factor": "Class Baseline", "Impact": base_val, "Measure": "absolute", "Label": f"{base_val:.1f}%"},
            {"Factor": "Attendance", "Impact": contribs['Attendance (%)'], "Measure": "relative", "Label": f"{contribs['Attendance (%)']:+.1f}%"},
            {"Factor": "Study Hours", "Impact": contribs['Daily Study Hours'], "Measure": "relative", "Label": f"{contribs['Daily Study Hours']:+.1f}%"},
            {"Factor": "Sleep Hours", "Impact": contribs['Daily Sleep Hours'], "Measure": "relative", "Label": f"{contribs['Daily Sleep Hours']:+.1f}%"},
            {"Factor": "Exercise", "Impact": contribs['Daily Exercise Hours'], "Measure": "relative", "Label": f"{contribs['Daily Exercise Hours']:+.1f}%"},
            {"Factor": "Screen Time", "Impact": contribs['Daily Screen Time'], "Measure": "relative", "Label": f"{contribs['Daily Screen Time']:+.1f}%"},
            {"Factor": "Predicted Total", "Impact": 0, "Measure": "total", "Label": f"{raw_prediction:.1f}%"},
        ])

        fig_waterfall = go.Figure(go.Waterfall(
            name="Score Breakdown",
            orientation="v",
            measure=waterfall_df["Measure"],
            x=waterfall_df["Factor"],
            textposition="outside",
            text=waterfall_df["Label"],
            y=waterfall_df["Impact"],
            connector={"line": {"color": "rgba(255,255,255,0.2)"}},
            decreasing={"marker": {"color": "#ef4444"}},
            increasing={"marker": {"color": "#10b981"}},
            totals={"marker": {"color": "#6366f1"}}
        ))

        fig_waterfall.update_layout(
            title={"text": "<b>Habit Impact Breakdown on Forecast</b>", "font": {"size": 14, "color": "#f1f5f9"}},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#94a3b8", "family": "Plus Jakarta Sans"},
            margin=dict(l=20, r=20, t=40, b=20),
            height=290,
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Score Points (%)")
        )

        st.plotly_chart(fig_waterfall, width="stretch")

    # Secondary Visuals Row
    st.markdown("---")
    rcol1, rcol2 = st.columns([1, 1], gap="large")

    with rcol1:
        with st.container(border=True):
            st.markdown('<div class="section-title">🕸️ Habit Balance Profile vs Class Average</div>', unsafe_allow_html=True)
            
            avg_att, avg_study, avg_screen, avg_sleep, avg_ex = get_class_averages()

            categories = ['Attendance', 'Study Hours', 'Low Screen Time', 'Sleep Hours', 'Exercise']
            user_vals = normalize_radar_values(attendance, study_hours, screen_time, sleep_hours, exercise_hours)
            class_vals = normalize_radar_values(avg_att, avg_study, avg_screen, avg_sleep, avg_ex)

            fig_radar = go.Figure()
            fig_radar.add_trace(go.Scatterpolar(
                r=user_vals, theta=categories, fill='toself', name='Your Profile',
                line_color='#818cf8', fillcolor='rgba(129, 140, 248, 0.3)'
            ))
            fig_radar.add_trace(go.Scatterpolar(
                r=class_vals, theta=categories, fill='toself', name='Class Average',
                line_color='#94a3b8', fillcolor='rgba(148, 163, 184, 0.15)'
            ))

            fig_radar.update_layout(
                polar=dict(
                    radialaxis=dict(visible=False, range=[0, 10]),
                    bgcolor="rgba(15, 23, 42, 0.4)"
                ),
                paper_bgcolor="rgba(0,0,0,0)",
                font={"color": "#cbd5e1", "family": "Plus Jakarta Sans"},
                margin=dict(l=40, r=40, t=20, b=20),
                height=300,
                showlegend=True,
                legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5)
            )
            st.plotly_chart(fig_radar, width="stretch")

    with rcol2:
        with st.container(border=True):
            st.markdown('<div class="section-title">💡 High-Impact Recommendations</div>', unsafe_allow_html=True)

            tips = []
            def sim_gain(col_name, new_val):
                test_df = input_df.copy()
                test_df[col_name] = new_val
                _, new_score = predict_clamped(test_df)
                return new_score - prediction

            if screen_time > 3.5:
                potential_gain = sim_gain('Daily Screen Time (Hours)', 3.0)
                if potential_gain >= 0.3:
                    tips.append(f"📱 **Reduce Screen Time:** Trimming screen time to 3.0 hrs adds **+{potential_gain:.1f}%** to your predicted score!")
            if study_hours < 4.5:
                potential_gain = sim_gain('Daily Study Hours', 4.5)
                if potential_gain >= 0.3:
                    tips.append(f"📚 **Increase Study Hours:** Boosting daily study to 4.5 hrs unlocks a **+{potential_gain:.1f}%** score gain.")
            if exercise_hours < 1.5:
                potential_gain = sim_gain('Daily Exercise (Hours)', 1.5)
                if potential_gain >= 0.3:
                    tips.append(f"🏃 **Physical Activity:** Adding exercise up to 1.5 hrs gives a **+{potential_gain:.1f}%** boost.")
            if attendance < 92.0:
                potential_gain = sim_gain('Attendance (%)', 92.0)
                if potential_gain >= 0.3:
                    tips.append(f"🏫 **Attendance Push:** Raising attendance to 92% provides a **+{potential_gain:.1f}%** cushion.")
            if sleep_hours < 7.5:
                potential_gain = sim_gain('Daily Sleep (Hours)', 7.5)
                if potential_gain >= 0.3:
                    tips.append(f"😴 **Sleep Optimization:** Getting 7.5 hrs of sleep adds **+{potential_gain:.1f}%** to your forecast.")

            if not tips:
                tips.append("🎉 **Phenomenal Balance!** You are operating at peak academic efficiency across all habit metrics!")

            for tip in tips:
                st.markdown(f'<div class="tip-box">{tip}</div>', unsafe_allow_html=True)

# ==========================================
# TAB 2: GOAL PLANNER & TARGET CALCULATOR
# ==========================================
with tab2:
    with st.container(border=True):
        st.markdown('<div class="section-title">🎯 Set Your Target Exam Score & Build a Strategy</div>', unsafe_allow_html=True)

        col_g1, col_g2 = st.columns([1, 1.2], gap="large")

        with col_g1:
            target_score = st.slider(
                "Desired Target Score (%)",
                min_value=60.0, max_value=98.0,
                value=88.0, step=1.0
            )
            
            score_gap = target_score - prediction

            if score_gap <= 0:
                st.success(f"🎉 **Target Met!** Your current habits already project a score of **{prediction:.1f}%**, exceeding your **{target_score:.0f}%** target!")
                st.info("Maintain your current attendance, sleep, and low screen time to lock in this result.")
            else:
                st.warning(f"🎯 **Target Gap:** You need **+{score_gap:.1f} percentage points** to reach your target of **{target_score:.0f}%**.")
                st.markdown("#### 🚀 Recommended Action Strategies:")

                strategies_shown = 0

                def find_single_habit_target(col_name, candidates):
                    for val in candidates:
                        cand_df = input_df.copy()
                        cand_df[col_name] = val
                        _, cand_score = predict_clamped(cand_df)
                        if cand_score >= target_score:
                            return val
                    return None

                # Strategy 1: Screen Cut Strategy
                if screen_time > 0.0:
                    s_target = find_single_habit_target(
                        'Daily Screen Time (Hours)',
                        np.arange(max(0.0, screen_time - 0.5), -0.01, -0.5)
                    )
                    if s_target is not None:
                        cut = screen_time - s_target
                        st.markdown(f"**Plan A (Digital Detox):** Cut screen time by **{cut:.1f} hrs/day** (from {screen_time:.1f}h to {s_target:.1f}h).")
                        strategies_shown += 1

                # Strategy 2: Study Boost Strategy (respecting 24h daily limit)
                max_study_24h = min(14.0, max(study_hours, 24.0 - (screen_time + sleep_hours + exercise_hours)))
                if study_hours < max_study_24h:
                    st_target = find_single_habit_target(
                        'Daily Study Hours',
                        np.arange(min(max_study_24h, study_hours + 0.5), max_study_24h + 0.01, 0.5)
                    )
                    if st_target is not None:
                        add = st_target - study_hours
                        st.markdown(f"**Plan B (Academic Surge):** Increase daily study by **{add:.1f} hrs/day** (from {study_hours:.1f}h to {st_target:.1f}h).")
                        strategies_shown += 1

                # Strategy 3: Exercise Boost Strategy (respecting 24h daily limit)
                max_ex_24h = min(3.5, max(exercise_hours, 24.0 - (study_hours + screen_time + sleep_hours)))
                if exercise_hours < max_ex_24h:
                    ex_target = find_single_habit_target(
                        'Daily Exercise (Hours)',
                        np.arange(min(max_ex_24h, exercise_hours + 0.5), max_ex_24h + 0.01, 0.5)
                    )
                    if ex_target is not None:
                        add_ex = ex_target - exercise_hours
                        st.markdown(f"**Plan C (Fitness Synergy):** Increase daily exercise by **{add_ex:.1f} hrs/day** (from {exercise_hours:.1f}h to {ex_target:.1f}h).")
                        strategies_shown += 1

                # Strategy 4: Attendance Boost Strategy
                if attendance < 100.0:
                    att_target = find_single_habit_target(
                        'Attendance (%)',
                        np.arange(min(100.0, attendance + 1.0), 100.01, 1.0)
                    )
                    if att_target is not None:
                        add_att = att_target - attendance
                        st.markdown(f"**Plan D (Attendance Boost):** Raise attendance by **+{add_att:.0f}%** (from {attendance:.0f}% to {att_target:.0f}%).")
                        strategies_shown += 1

                if strategies_shown == 0:
                    st.info("💡 This gap requires a combined habit adjustment. Mix higher attendance, lower screen time, and extra study/exercise in the **Interactive Target Simulator** on the right.")

        with col_g2:
            st.markdown("#### 🎛️ Interactive Target Simulator")
            st.caption(f"Adjust habits within a 24-hour day (includes **{sleep_hours:.1f}h** sleep from Tab 1):")

            def _floor_half(val):
                return max(0.0, np.floor(val * 2.0) / 2.0)

            def _enforce_sim_budget(changed_key):
                other_keys = [k for k in ("sim_study", "sim_screen", "sim_ex") if k != changed_key]
                other_sum = sum(float(st.session_state.get(k, 0.0)) for k in other_keys)
                max_allowed = _floor_half(24.0 - sleep_hours - other_sum)
                if float(st.session_state[changed_key]) > max_allowed:
                    st.session_state[changed_key] = max_allowed
                    st.session_state["sim_cap_notice"] = True
                else:
                    st.session_state["sim_cap_notice"] = False

            # Initialize simulator session state within 24h budget
            init_study = min(12.0, float(study_hours))
            init_screen = min(14.0, float(screen_time))
            init_ex = min(4.0, float(exercise_hours))
            if "sim_study" not in st.session_state:
                st.session_state["sim_study"] = init_study
            if "sim_screen" not in st.session_state:
                st.session_state["sim_screen"] = init_screen
            if "sim_ex" not in st.session_state:
                st.session_state["sim_ex"] = init_ex

            # Ensure combined simulator habits + sleep never exceed 24h (e.g. if Tab 1 sleep increased)
            excess = (
                float(st.session_state["sim_study"])
                + float(st.session_state["sim_screen"])
                + float(st.session_state["sim_ex"])
                + sleep_hours
                - 24.0
            )
            if excess > 0:
                for k in ("sim_screen", "sim_study", "sim_ex"):
                    if excess <= 0:
                        break
                    cur_v = float(st.session_state[k])
                    trim = min(cur_v, np.ceil(excess * 2.0) / 2.0)
                    st.session_state[k] = max(0.0, cur_v - trim)
                    excess -= trim

            sim_study = st.slider(
                "Simulated Study Hours", 0.0, 12.0, step=0.5,
                key="sim_study", on_change=_enforce_sim_budget, args=("sim_study",)
            )
            sim_screen = st.slider(
                "Simulated Screen Time", 0.0, 14.0, step=0.5,
                key="sim_screen", on_change=_enforce_sim_budget, args=("sim_screen",)
            )
            sim_exercise = st.slider(
                "Simulated Exercise Hours", 0.0, 4.0, step=0.5,
                key="sim_ex", on_change=_enforce_sim_budget, args=("sim_ex",)
            )

            sim_total_hours = sim_study + sim_screen + sim_exercise + sleep_hours
            remaining_hours = max(0.0, 24.0 - sim_total_hours)
            st.caption(f"⏱️ Daily Time Allocated: **{sim_total_hours:.1f} / 24.0 hrs** ({remaining_hours:.1f} hrs unallocated)")
            if st.session_state.get("sim_cap_notice"):
                st.info("⏳ Capped to stay within your **24-hour** daily budget. Reduce another habit or sleep to increase this further.")

            sim_df = pd.DataFrame([{
                'Attendance (%)': attendance,
                'Daily Study Hours': sim_study,
                'Daily Screen Time (Hours)': sim_screen,
                'Daily Sleep (Hours)': sleep_hours,
                'Daily Exercise (Hours)': sim_exercise
            }])

            sim_score = max(0.0, min(100.0, float(model.predict(sim_df)[0])))
            progress = min(1.0, sim_score / target_score)

            st.progress(progress)
            st.markdown(f"**Simulated Score:** `{sim_score:.1f}%` / **Target:** `{target_score:.0f}%` ({'✅ Goal Reached' if sim_score >= target_score else '🔄 In Progress'})")

# ==========================================
# TAB 3: CLASS BENCHMARK ANALYTICS
# ==========================================
with tab3:
    if df_class is not None:
        with st.container(border=True):
            st.markdown('<div class="section-title">📊 Dataset Overview & Class Distributions</div>', unsafe_allow_html=True)

            col_b1, col_b2, col_b3, col_b4 = st.columns(4)
            col_b1.metric("Classmates Count", len(df_class))
            col_b2.metric("Average Class Score", f"{df_class['Final Exam Score (%)'].mean():.1f}%")
            col_b3.metric("Highest Exam Score", f"{df_class['Final Exam Score (%)'].max():.1f}%")
            col_b4.metric("Avg Study Hours", f"{df_class['Daily Study Hours'].mean():.1f} hrs")

            st.markdown("---")

            scol1, scol2 = st.columns([1, 1], gap="large")

            with scol1:
                fig_hist = px.histogram(
                    df_class, x="Final Exam Score (%)", nbins=20,
                    title="Class Score Distribution",
                    color_discrete_sequence=['#6366f1'],
                    marginal="box"
                )
                fig_hist.add_vline(x=prediction, line_dash="dash", line_color="#f472b6", annotation_text=f"Your Score: {prediction:.1f}%")
                fig_hist.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font={"color": "#94a3b8", "family": "Plus Jakarta Sans"}
                )
                st.plotly_chart(fig_hist, width="stretch")

            with scol2:
                fig_scatter = px.scatter(
                    df_class, x="Daily Study Hours", y="Final Exam Score (%)",
                    color="Daily Screen Time (Hours)", size="Attendance (%)",
                    hover_name="Student Identifier" if "Student Identifier" in df_class.columns else None,
                    title="Study Hours vs Score (Color: Screen Time, Size: Attendance)",
                    color_continuous_scale="Viridis"
                )
                fig_scatter.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font={"color": "#94a3b8", "family": "Plus Jakarta Sans"}
                )
                st.plotly_chart(fig_scatter, width="stretch")

        with st.expander("📄 View Full Classmate Dataset"):
            st.dataframe(df_class, width="stretch")
    else:
        st.info("Class dataset file (`classmate_data.csv`) not detected.")

# ==========================================
# TAB 4: SIDE-BY-SIDE SCENARIO TESTING
# ==========================================
with tab4:
    with st.container(border=True):
        st.markdown('<div class="section-title">⚖️ Compare Two Habit Scenarios Side-by-Side</div>', unsafe_allow_html=True)

        scen_col1, scen_col2 = st.columns(2, gap="large")

        with scen_col1:
            st.markdown("### 🅰️ Scenario A (Current Setup)")
            st.markdown(f"- **Attendance:** `{attendance:.1f}%`")
            st.markdown(f"- **Study Hours:** `{study_hours:.1f} hrs`")
            st.markdown(f"- **Screen Time:** `{screen_time:.1f} hrs`")
            st.markdown(f"- **Sleep Hours:** `{sleep_hours:.1f} hrs`")
            st.markdown(f"- **Exercise:** `{exercise_hours:.1f} hrs`")
            st.markdown(f"### Score A: **{prediction:.1f}%**")

        with scen_col2:
            st.markdown("### 🅱️ Scenario B (Experimental Setup)")
            b_att = st.slider("Scenario B Attendance (%)", 50.0, 100.0, float(attendance), key="b_att")
            b_study = st.slider("Scenario B Study Hours", 0.0, 14.0, min(14.0, float(study_hours) + 1.0), key="b_study")
            b_screen = st.slider("Scenario B Screen Time", 0.0, 16.0, max(0.0, float(screen_time) - 1.5), key="b_screen")
            b_sleep = st.slider("Scenario B Sleep Hours", 3.0, 12.0, float(sleep_hours), key="b_sleep")
            b_ex = st.slider("Scenario B Exercise", 0.0, 5.0, min(5.0, float(exercise_hours) + 0.5), key="b_ex")

            b_total_hours = b_study + b_screen + b_sleep + b_ex
            if b_total_hours > 24.0:
                st.warning(f"⏰ Scenario B habits total **{b_total_hours:.1f} hrs/day** (> 24 hrs).")

            b_df = pd.DataFrame([{
                'Attendance (%)': b_att,
                'Daily Study Hours': b_study,
                'Daily Screen Time (Hours)': b_screen,
                'Daily Sleep (Hours)': b_sleep,
                'Daily Exercise (Hours)': b_ex
            }])
            score_b = max(0.0, min(100.0, float(model.predict(b_df)[0])))
            delta = score_b - prediction

            st.markdown(f"### Score B: **{score_b:.1f}%**")
            if delta > 0:
                st.markdown(f"<span style='color:#34d399; font-weight:800; font-size:1.3rem;'>▲ +{delta:.1f}% Score Gain!</span>", unsafe_allow_html=True)
            elif delta < 0:
                st.markdown(f"<span style='color:#f87171; font-weight:800; font-size:1.3rem;'>▼ {delta:.1f}% Score Drop</span>", unsafe_allow_html=True)
            else:
                st.markdown("<span style='color:#94a3b8; font-weight:800; font-size:1.3rem;'> Equal Scores</span>", unsafe_allow_html=True)

# Footer
st.markdown(f"""
    <div style="text-align: center; color: #64748b; font-size: 0.85rem; margin-top: 40px; padding: 20px 0;">
        🤖 Student Performance Prediction System &bull; Powered by Scikit-Learn ({MODEL_NAME}) & Streamlit
    </div>
""", unsafe_allow_html=True)