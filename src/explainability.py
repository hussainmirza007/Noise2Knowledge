import shap
import matplotlib.pyplot as plt

class Explainer:
    def __init__(self, model):
        self.model = model

    def analyze_feature_importance(self, X, feature_names):
        """Uses SHAP to analyze feature importance."""
        # For tree-based models (RF, XGBoost)
        try:
            explainer = shap.TreeExplainer(self.model)
            shap_values = explainer.shap_values(X)
        except:
            # Fallback for linear models
            explainer = shap.LinearExplainer(self.model, X)
            shap_values = explainer.shap_values(X)
            
        return explainer, shap_values

    def plot_summary(self, shap_values, X, feature_names):
        """Generates a SHAP summary plot."""
        fig, ax = plt.subplots(figsize=(10, 6))
        shap.summary_plot(shap_values, X, feature_names=feature_names, show=False)
        return fig
