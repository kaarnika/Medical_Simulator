# dashboard.py (with Treatment Simulation panel)
import streamlit as st
import pandas as pd
import numpy as np
import shap
import pickle
import matplotlib.pyplot as plt
import streamlit.components.v1 as components

# --- Load model and feature order ---
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('columns.pkl', 'rb') as f:
    feature_order = pickle.load(f)

# --- SHAP explainer ---
explainer = shap.TreeExplainer(model)

st.set_page_config(page_title="Stroke Risk Prediction", layout="wide")
st.title("🧠 Stroke Risk Prediction Dashboard")
st.markdown("Predict stroke risk and explore 'what-if' simulations with explainable AI.")

# --- User input (current patient) ---
st.sidebar.header("Patient Inputs")
age = st.sidebar.slider("Age", 0, 100, 50)
hypertension = st.sidebar.selectbox("Hypertension", [0, 1])
heart_disease = st.sidebar.selectbox("Heart Disease", [0, 1])
avg_glucose_level = st.sidebar.slider("Avg Glucose Level", 50.0, 300.0, 100.0)
bmi = st.sidebar.slider("BMI", 10.0, 60.0, 25.0)
gender = st.sidebar.selectbox("Gender", ['Male', 'Female', 'Other'])
ever_married = st.sidebar.selectbox("Ever Married", ['Yes', 'No'])
work_type = st.sidebar.selectbox("Work Type", ['Private', 'Self-employed', 'Govt_job', 'children', 'Never_worked'])
Residence_type = st.sidebar.selectbox("Residence Type", ['Urban', 'Rural'])
smoking_status = st.sidebar.selectbox("Smoking Status", ['formerly smoked', 'never smoked', 'smokes', 'Unknown'])

# Encode input
input_dict = {
    'gender': {'Male': 1, 'Female': 0, 'Other': 2}[gender],
    'age': age,
    'hypertension': hypertension,
    'heart_disease': heart_disease,
    'ever_married': {'Yes': 1, 'No': 0}[ever_married],
    'work_type': {'Private': 2, 'Self-employed': 3, 'Govt_job': 0, 'children': 4, 'Never_worked': 1}[work_type],
    'Residence_type': {'Urban': 1, 'Rural': 0}[Residence_type],
    'avg_glucose_level': avg_glucose_level,
    'bmi': bmi,
    'smoking_status': {'formerly smoked': 1, 'never smoked': 2, 'smokes': 3, 'Unknown': 0}[smoking_status]
}

# Ensure same column order as training
input_df = pd.DataFrame([input_dict])[feature_order]

# --- Baseline prediction & SHAP ---
prediction = model.predict_proba(input_df)[0][1]
risk_percent = prediction * 100
st.metric("Predicted Stroke Risk (baseline)", f"{risk_percent:.2f}%")

# SHAP for baseline
shap_values = explainer(input_df)
sample_expl = shap_values[0]

# handle multi-class SHAP (select positive class)
if sample_expl.values.ndim == 2 and sample_expl.values.shape[1] > 1:
    positive_class_index = 1
    single_class_values = sample_expl.values[:, positive_class_index]
    base_val = sample_expl.base_values[positive_class_index] if hasattr(sample_expl.base_values, "__len__") else sample_expl.base_values
    sample_expl = shap.Explanation(
        values=single_class_values,
        base_values=base_val,
        data=sample_expl.data,
        feature_names=sample_expl.feature_names
    )

# Build baseline SHAP dataframe
shap_value_row = np.ravel(sample_expl.values)
feature_names = list(sample_expl.feature_names)
if len(feature_names) != len(shap_value_row):
    feature_names = [f"Feature_{i}" for i in range(len(shap_value_row))]
shap_df = pd.DataFrame({"Feature": feature_names, "SHAP Value": shap_value_row}).sort_values("SHAP Value", key=lambda x: abs(x), ascending=False).reset_index(drop=True)

# --- Explainable AI visuals (baseline) ---
st.subheader("Explainable AI Analysis (Baseline)")
st.write("Top features influencing the baseline prediction:")

# Bar plot (baseline)
fig_bar, ax_bar = plt.subplots(figsize=(8, 5))
top_plot = shap_df.head(10)
colors = ['#d62728' if v > 0 else '#1f77b4' for v in top_plot['SHAP Value']]
top_plot.plot(kind='barh', x='Feature', y='SHAP Value', ax=ax_bar, legend=False, color=colors)
ax_bar.set_xlabel("SHAP Value (Impact on Risk)")
ax_bar.set_title("Baseline - Top Contributing Features")
plt.gca().invert_yaxis()
plt.tight_layout()
st.pyplot(fig_bar)

# Custom color-coded waterfall (baseline) with safe handling
st.write("### Detailed SHAP Waterfall Plot (Baseline)")
try:
    max_display_safe = min(len(sample_expl.values), 10)
    sorted_idx = np.argsort(np.abs(sample_expl.values))[::-1][:max_display_safe]
    sorted_features = [feature_names[i] for i in sorted_idx]
    sorted_values = sample_expl.values[sorted_idx]
    colors = ['#d62728' if v > 0 else '#1f77b4' for v in sorted_values]
    fig_w, ax_w = plt.subplots(figsize=(8, 5))
    ax_w.barh(sorted_features, sorted_values, color=colors)
    ax_w.axvline(0, color='black', linewidth=1)
    ax_w.set_xlabel("SHAP Value (Impact on Risk)")
    ax_w.set_title("Baseline - Top Factors Affecting Stroke Risk")
    plt.gca().invert_yaxis()
    st.pyplot(fig_w)
except Exception as e:
    st.write("Could not render baseline waterfall plot; showing SHAP table instead.")
    st.exception(e)

st.write("### Baseline SHAP Values Table")
st.dataframe(shap_df)

# --- Simulation panel ---
st.markdown("---")
st.header("🧪 Treatment Simulation (What-if analysis)")
st.write("Adjust interventions below to simulate how the predicted risk changes.")

col1, col2 = st.columns(2)
with col1:
    sim_bmi = st.slider("Simulated BMI", 10.0, 60.0, float(bmi), key="sim_bmi")
    sim_glucose = st.slider("Simulated Avg Glucose", 50.0, 300.0, float(avg_glucose_level), key="sim_glucose")
with col2:
    sim_hypertension = st.selectbox("Simulated Hypertension", [0, 1], index=0 if hypertension==0 else 1, key="sim_hypertension")
    sim_smoking = st.selectbox("Simulated Smoking Status", ['formerly smoked', 'never smoked', 'smokes', 'Unknown'],
                               index=['formerly smoked','never smoked','smokes','Unknown'].index(smoking_status), key="sim_smoking")

# Build simulated input dict (copy baseline and modify)
sim_input = input_dict.copy()
sim_input['bmi'] = sim_bmi
sim_input['avg_glucose_level'] = sim_glucose
sim_input['hypertension'] = sim_hypertension
sim_input['smoking_status'] = {'formerly smoked': 1, 'never smoked': 2, 'smokes': 3, 'Unknown': 0}[sim_smoking]

sim_df = pd.DataFrame([sim_input])[feature_order]

# Simulated prediction & SHAP
sim_prediction = model.predict_proba(sim_df)[0][1]
sim_risk_percent = sim_prediction * 100

# Display comparison metrics
col_a, col_b, col_c = st.columns([1,1,1])
col_a.metric("Baseline Risk", f"{risk_percent:.2f}%")
col_b.metric("Simulated Risk", f"{sim_risk_percent:.2f}%")
delta = sim_risk_percent - risk_percent
delta_label = f"{delta:+.2f}%"
color = "normal" if delta == 0 else ("inverse" if delta < 0 else "off")
# Show delta (green if reduced, red if increased)
if delta < 0:
    col_c.metric("Change (sim - base)", delta_label, delta_label, delta_color="normal")
else:
    col_c.metric("Change (sim - base)", delta_label, delta_label, delta_color="off")

# Run SHAP for simulated input
sim_shap_values = explainer(sim_df)
sim_expl = sim_shap_values[0]
# Handle multi-class for sim
if sim_expl.values.ndim == 2 and sim_expl.values.shape[1] > 1:
    positive_class_index = 1
    single_class_values = sim_expl.values[:, positive_class_index]
    base_val_sim = sim_expl.base_values[positive_class_index] if hasattr(sim_expl.base_values, "__len__") else sim_expl.base_values
    sim_expl = shap.Explanation(
        values=single_class_values,
        base_values=base_val_sim,
        data=sim_expl.data,
        feature_names=sim_expl.feature_names
    )

# Build simulated SHAP df
sim_values = np.ravel(sim_expl.values)
sim_feature_names = list(sim_expl.feature_names)
if len(sim_feature_names) != len(sim_values):
    sim_feature_names = [f"Feature_{i}" for i in range(len(sim_values))]
sim_shap_df = pd.DataFrame({"Feature": sim_feature_names, "SHAP Value": sim_values}).sort_values("SHAP Value", key=lambda x: abs(x), ascending=False).reset_index(drop=True)

# --- Visual comparison ---
st.subheader("Simulation Results: SHAP Comparison")

# Comparison bar (baseline vs simulated risk)
fig_cmp, ax_cmp = plt.subplots(figsize=(6,3))
ax_cmp.bar(['Baseline','Simulated'], [risk_percent, sim_risk_percent], color=['#888888','#4CAF50' if delta<0 else '#d62728'])
ax_cmp.set_ylabel("Stroke Risk (%)")
ax_cmp.set_title("Baseline vs Simulated Risk")
for i, v in enumerate([risk_percent, sim_risk_percent]):
    ax_cmp.text(i, v + 0.5, f"{v:.2f}%", ha='center')
st.pyplot(fig_cmp)

# Simulated SHAP bar
fig_sbar, ax_sbar = plt.subplots(figsize=(8,5))
top_sim = sim_shap_df.head(10)
colors_sim = ['#d62728' if v > 0 else '#1f77b4' for v in top_sim['SHAP Value']]
top_sim.plot(kind='barh', x='Feature', y='SHAP Value', ax=ax_sbar, legend=False, color=colors_sim)
ax_sbar.set_title("Simulated - Top Contributing Features")
ax_sbar.set_xlabel("SHAP Value (Impact on Risk)")
plt.gca().invert_yaxis()
plt.tight_layout()
st.pyplot(fig_sbar)

# Custom waterfall for simulated (color coded)
st.write("### Detailed SHAP Waterfall Plot (Simulated)")
try:
    max_display_sim = min(len(sim_expl.values), 10)
    sorted_idx_sim = np.argsort(np.abs(sim_expl.values))[::-1][:max_display_sim]
    s_features = [sim_feature_names[i] for i in sorted_idx_sim]
    s_values = sim_expl.values[sorted_idx_sim]
    s_colors = ['#d62728' if v > 0 else '#1f77b4' for v in s_values]
    fig_sw, ax_sw = plt.subplots(figsize=(8,5))
    ax_sw.barh(s_features, s_values, color=s_colors)
    ax_sw.axvline(0, color='black', linewidth=1)
    ax_sw.set_xlabel("SHAP Value (Impact on Risk)")
    ax_sw.set_title("Simulated - Top Factors Affecting Stroke Risk")
    plt.gca().invert_yaxis()
    st.pyplot(fig_sw)
except Exception as e:
    st.write("Could not render simulated waterfall plot; showing SHAP table instead.")
    st.exception(e)

st.write("### Simulated SHAP Values Table")
st.dataframe(sim_shap_df)

# --- AI-generated comparison text & tailored advice ---
st.subheader("Interpretation & Suggested Interventions")
# Top changes summary
changed_features = []
for f in sim_shap_df['Feature'].head(8):
    base_val = shap_df[shap_df['Feature'] == f]['SHAP Value'].values
    sim_val = sim_shap_df[sim_shap_df['Feature'] == f]['SHAP Value'].values
    if base_val.size and sim_val.size:
        diff = sim_val[0] - base_val[0]
        if abs(diff) > 0.01:  # small threshold to show meaningful changes
            changed_features.append((f, base_val[0], sim_val[0], diff))

if changed_features:
    st.write("Changes in importance for top features (baseline → simulated):")
    for f, b, s, d in changed_features:
        st.write(f"- **{f}**: {b:.3f} → {s:.3f} (Δ {d:+.3f})")
else:
    st.write("No major changes detected in the top features for this simulation.")

# Tailored advice (only for features increasing baseline risk)
advice_map = {
    "hypertension": "Manage blood pressure: medication adherence, reduce salt, exercise.",
    "heart_disease": "Cardiology evaluation and adherence to treatment.",
    "avg_glucose_level": "Improve glycemic control: diet, meds as prescribed, monitoring.",
    "bmi": "Weight reduction via diet and exercise programs.",
    "smoking_status": "Smoking cessation programs, counseling."
}
advice_lines = []
for feature, shap_val in zip(shap_df["Feature"].head(8), shap_df["SHAP Value"].head(8)):
    if shap_val > 0 and feature in advice_map:
        advice_lines.append(f"- **{feature}**: {advice_map[feature]}")

if advice_lines:
    st.markdown("**Suggested actions to reduce risk (based on baseline drivers):**")
    for line in advice_lines:
        st.markdown(line)
else:
    st.markdown("General preventive measures: balanced diet, physical activity, stress management, and regular health screenings.")

#st.markdown("---")
#st.markdown("**Disclaimer:** This simulation is illustrative and educational. It uses a machine learning model trained on provided data and provides suggestions based on feature importance. It is not a substitute for professional medical advice. Always consult a clinician for diagnosis and treatment.")

# --- Tableau embed (bottom) ---
st.write("### Interactive Tableau Dashboard")
components.iframe(
    "https://public.tableau.com/views/chart1_17548143112000/Dashboard1?:embed=y&:showVizHome=no&:display_count=no",
    width=1200,
    height=800
)
