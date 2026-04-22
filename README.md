# 🔬 Data-Centric AI Research Lab

A systematic framework for studying the impact of data quality on machine learning performance. This project implements principles of **Data-Centric AI**, focusing on improving datasets rather than just models.

## 🌟 Core Features
- **Synthetic Research Dataset**: Generates a 'Credit Risk' dataset with realistic features and controlled noise.
- **Noise Injection**: Support for Label Noise, Outliers, and Feature Noise (Gaussian).
- **Detection Suite**:
  - Confidence-based filtering (model probability analysis).
  - Outlier detection (Isolation Forest, Local Outlier Factor).
  - Ensemble disagreement analysis.
- **Cleaning Strategies**:
  - Removal of noisy samples.
  - Model-based relabeling (consensus).
  - Sample weighting (downweighting suspicious data).
- **Evaluation Framework**:
  - Robust Cross-Validation.
  - Data Ablation Study (Performance vs. Dataset Size/Cleaning).
- **Explainability & Fairness**:
  - SHAP analysis to see how noise affects feature importance.
  - Demographic bias check to ensure cleaning doesn't harm fairness.

## 🛠️ Tech Stack
- **Python 3.8+**
- **Streamlit** (Research Dashboard)
- **Scikit-Learn & XGBoost** (ML Core)
- **SHAP** (Explainability)
- **Plotly & Seaborn** (Visualizations)

## 🚀 Getting Started

### 1. Setup Environment
```bash
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch the Research Lab
```bash
streamlit run app.py
```

## 📂 Project Structure
- `src/data_manager.py`: Dataset generation and noise injection.
- `src/detection.py`: Advanced noise detection algorithms.
- `src/cleaning.py`: Data mitigation strategies.
- `src/evaluation.py`: Cross-validation and ablation logic.
- `src/explainability.py`: SHAP integration.
- `src/fairness.py`: Bias and disparity checking.
- `app.py`: Interactive Streamlit dashboard.

## 📜 Research Report
See [report.md](report.md) for the full methodology and analysis of findings.
