import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from src.data_manager import DataManager
from src.detection import NoiseDetector
from src.cleaning import DataCleaner
from src.models import get_models
from src.evaluation import Evaluator
from src.explainability import Explainer
from src.fairness import FairnessChecker

# Page Config
st.set_page_config(page_title="Data-Centric AI Research Lab", layout="wide")

st.title("🔬 Data-Centric AI Research Lab")
st.markdown("""
This platform systematically investigates the impact of **Data Quality** on Machine Learning performance.
Aligning with Data-Centric AI principles, we focus on iterating on the data rather than the model.
""")

# Initialize components
dm = DataManager()
detector = NoiseDetector()
cleaner = DataCleaner()
evaluator = Evaluator()
fairness = FairnessChecker()
models = get_models()

# Sidebar - Experiment Configuration
st.sidebar.header("⚙️ Experiment Config")
n_samples = st.sidebar.slider("Number of Samples", 500, 5000, 2000)
noise_type = st.sidebar.selectbox("Noise Type", ["Label Noise", "Outliers", "Feature Noise", "Mixed"])
noise_level = st.sidebar.slider("Noise Intensity", 0.0, 0.5, 0.2)

# Step 1: Data Generation
if 'df' not in st.session_state:
    df, y = dm.generate_research_dataset(n_samples=n_samples)
    st.session_state.df = df
    st.session_state.y = y
    st.session_state.clean_y = y.copy()

df = st.session_state.df
y = st.session_state.y

# Inject Noise
if st.sidebar.button("Inject Noise & Reset"):
    df_noisy, y_noisy = dm.generate_research_dataset(n_samples=n_samples)
    
    if noise_type == "Label Noise" or noise_type == "Mixed":
        y_noisy, _ = dm.inject_label_noise(y_noisy, noise_level)
    if noise_type == "Outliers" or noise_type == "Mixed":
        df_noisy, _ = dm.inject_outliers(df_noisy, n_outliers=int(n_samples * noise_level * 0.5))
    if noise_type == "Feature Noise" or noise_type == "Mixed":
        df_noisy = dm.inject_feature_noise(df_noisy, noise_level)
        
    st.session_state.df = df_noisy
    st.session_state.y = y_noisy
    st.rerun()

# Layout
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📊 Dataset Overview")
    st.write(df.head())
    st.info(f"Target distribution: {np.bincount(y)}")
    
    # Visualization of features
    fig_dist = px.histogram(df, x="income", color=y.astype(str), title="Income Distribution by Target")
    st.plotly_chart(fig_dist, use_container_width=True)

# Step 2: Noise Detection
st.divider()
st.header("🔍 Noise Detection & Analysis")
selected_model_name = st.selectbox("Select Model for Detection", list(models.keys()))
selected_model = models[selected_model_name]

if st.button("Detect Noise"):
    with st.spinner("Analyzing data quality..."):
        # Detect label noise via confidence
        is_label_noisy, conf_scores = detector.detect_label_noise_confidence(df, y, selected_model)
        # Detect outliers
        is_outlier = detector.detect_outliers_isolation_forest(df)
        
        st.session_state.is_label_noisy = is_label_noisy
        st.session_state.is_outlier = is_outlier
        st.session_state.conf_scores = conf_scores

if 'is_label_noisy' in st.session_state:
    c1, c2, c3 = st.columns(3)
    c1.metric("Suspected Label Noise", f"{sum(st.session_state.is_label_noisy)} samples")
    c2.metric("Detected Outliers", f"{sum(st.session_state.is_outlier)} samples")
    c3.metric("Total Flagged", f"{sum(st.session_state.is_label_noisy | st.session_state.is_outlier)} samples")
    
    fig_conf = px.histogram(st.session_state.conf_scores, nbins=50, title="Model Confidence Scores")
    st.plotly_chart(fig_conf, use_container_width=True)

# Step 3: Cleaning & Comparison
st.divider()
st.header("🧹 Data Cleaning & Performance")

cleaning_strategy = st.radio("Cleaning Strategy", ["No Cleaning", "Remove Flagged", "Relabel Suspects", "Sample Weighting"])

if st.button("Run Evaluation"):
    results = []
    
    # Define dataset to use
    X_train, y_train = df.values, y
    mask = st.session_state.is_label_noisy | st.session_state.is_outlier if 'is_label_noisy' in st.session_state else np.zeros(len(y), dtype=bool)
    
    # Baseline (Dirty)
    st.write("### Comparison Table")
    for name, model in models.items():
        # Dirty
        dirty_res = evaluator.evaluate_model(model, X_train, y_train)
        dirty_res['Model'] = name
        dirty_res['State'] = 'Dirty'
        results.append(dirty_res)
        
        # Cleaned
        if cleaning_strategy == "Remove Flagged":
            X_c, y_c = cleaner.filter_samples(X_train, y_train, mask)
            clean_res = evaluator.evaluate_model(model, X_c, y_c)
        elif cleaning_strategy == "Relabel Suspects":
            X_c, y_c = cleaner.relabel_samples(X_train, y_train, mask, model)
            clean_res = evaluator.evaluate_model(model, X_c, y_c)
        else:
            clean_res = dirty_res.copy() # Placeholder
            
        clean_res['Model'] = name
        clean_res['State'] = f'Cleaned ({cleaning_strategy})'
        results.append(clean_res)
        
    res_df = pd.DataFrame(results)
    st.table(res_df[['Model', 'State', 'accuracy', 'f1', 'roc_auc']])
    
    # Data Ablation Study
    st.subheader("📉 Data Ablation Study")
    ablation_df = evaluator.data_ablation_study(selected_model, X_train, y_train, mask)
    fig_abl = px.line(ablation_df, x='pct_noisy_removed', y='f1', title="F1-Score vs. Noisy Sample Removal")
    st.plotly_chart(fig_abl, use_container_width=True)

# Step 4: Explainability & Bias
st.divider()
st.header("🧠 Explainability & Fairness")

if st.button("Generate SHAP & Bias Report"):
    # SHAP
    explainer = Explainer(selected_model)
    selected_model.fit(df, y)
    sv_exp, sv = explainer.analyze_feature_importance(df, df.columns)
    
    st.subheader("Feature Importance (SHAP)")
    fig_shap = explainer.plot_summary(sv, df, df.columns)
    st.pyplot(fig_shap)
    
    # Bias
    st.subheader("Fairness Check")
    bias_res = fairness.evaluate_bias(selected_model, df.values, y, df['group_id'].values)
    st.json(bias_res)
    
    if 'is_label_noisy' in st.session_state:
        impact = fairness.check_cleaning_impact(df['group_id'].values, st.session_state.is_label_noisy)
        st.write("Cleaning Impact on Groups:")
        st.bar_chart(pd.DataFrame(impact, index=['Rate']))

st.sidebar.markdown("---")
st.sidebar.write("Developed for Data-Centric AI Research")
