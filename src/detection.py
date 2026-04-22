import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.model_selection import cross_val_predict
from sklearn.ensemble import RandomForestClassifier

class NoiseDetector:
    def __init__(self, seed=42):
        self.seed = seed

    def detect_outliers_isolation_forest(self, X):
        """Uses Isolation Forest to detect outliers."""
        iso = IsolationForest(contamination='auto', random_state=self.seed)
        preds = iso.fit_predict(X)
        return preds == -1 # True if outlier

    def detect_outliers_lof(self, X):
        """Uses Local Outlier Factor to detect outliers."""
        lof = LocalOutlierFactor(n_neighbors=20, contamination='auto')
        preds = lof.fit_predict(X)
        return preds == -1

    def detect_label_noise_confidence(self, X, y, model):
        """Identifies samples where the model is very unconfident or disagrees significantly."""
        # Use cross-validation to get 'clean' probabilities
        probs = cross_val_predict(model, X, y, cv=5, method='predict_proba')
        
        # Get probability of the true label
        true_label_probs = np.array([probs[i, label] for i, label in enumerate(y)])
        
        # Samples with very low probability for their given label are likely noisy
        is_noisy = true_label_probs < 0.2
        return is_noisy, true_label_probs

    def detect_ensemble_disagreement(self, X, y, models):
        """Identifies samples where an ensemble of models disagree with the label."""
        all_preds = []
        for name, model in models.items():
            preds = cross_val_predict(model, X, y, cv=3)
            all_preds.append(preds)
        
        all_preds = np.array(all_preds)
        # Disagreement: The majority of models disagree with the provided label
        mean_preds = np.mean(all_preds == y, axis=0)
        is_noisy = mean_preds < 0.5 
        return is_noisy
