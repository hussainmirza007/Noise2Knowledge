import pandas as pd
from sklearn.metrics import accuracy_score

class FairnessChecker:
    def __init__(self):
        pass

    def evaluate_bias(self, model, X, y, group_ids):
        """
        Evaluates whether model performance differs significantly between groups.
        group_ids: 0 or 1 representing different demographic groups.
        """
        preds = model.predict(X)
        
        results = {}
        for group in [0, 1]:
            mask = (group_ids == group)
            if any(mask):
                acc = accuracy_score(y[mask], preds[mask])
                results[f'group_{group}_accuracy'] = acc
        
        if 'group_0_accuracy' in results and 'group_1_accuracy' in results:
            results['disparity'] = abs(results['group_0_accuracy'] - results['group_1_accuracy'])
            
        return results

    def check_cleaning_impact(self, original_groups, cleaned_mask):
        """Checks if cleaning disproportionately removed samples from one group."""
        total_g0 = sum(original_groups == 0)
        total_g1 = sum(original_groups == 1)
        
        removed_g0 = sum((original_groups == 0) & cleaned_mask)
        removed_g1 = sum((original_groups == 1) & cleaned_mask)
        
        return {
            'group_0_removal_rate': removed_g0 / total_g0 if total_g0 > 0 else 0,
            'group_1_removal_rate': removed_g1 / total_g1 if total_g1 > 0 else 0
        }
