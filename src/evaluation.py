import numpy as np
import pandas as pd
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

class Evaluator:
    def __init__(self, seed=42):
        self.seed = seed
        self.metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']

    def evaluate_model(self, model, X, y, cv=5):
        """Performs robust cross-validation and returns metrics."""
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.seed)
        scores = cross_validate(model, X, y, cv=skf, scoring=self.metrics)
        
        results = {metric: np.mean(scores[f'test_{metric}']) for metric in self.metrics}
        results_std = {f"{metric}_std": np.std(scores[f'test_{metric}']) for metric in self.metrics}
        results.update(results_std)
        return results

    def data_ablation_study(self, model, X, y, noisy_mask, steps=10):
        """
        Gradually removes samples identified as noisy and tracks performance.
        """
        noisy_indices = np.where(noisy_mask)[0]
        # Shuffle noisy indices to remove them progressively
        np.random.shuffle(noisy_indices)
        
        results = []
        n_noisy = len(noisy_indices)
        
        # Initial performance (with all noise)
        res = self.evaluate_model(model, X, y)
        res['pct_noisy_removed'] = 0
        res['dataset_size'] = len(X)
        results.append(res)
        
        step_size = max(1, n_noisy // steps)
        
        for i in range(1, steps + 1):
            to_remove = noisy_indices[:i * step_size]
            X_clean = np.delete(X, to_remove, axis=0)
            y_clean = np.delete(y, to_remove, axis=0)
            
            if len(np.unique(y_clean)) < 2:
                break
                
            res = self.evaluate_model(model, X_clean, y_clean)
            res['pct_noisy_removed'] = (len(to_remove) / n_noisy) * 100
            res['dataset_size'] = len(X_clean)
            results.append(res)
            
        return pd.DataFrame(results)
