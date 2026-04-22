import numpy as np
import pandas as pd

class DataCleaner:
    def __init__(self):
        pass

    def filter_samples(self, X, y, mask):
        """Removes samples identified by the mask."""
        return X[~mask], y[~mask]

    def relabel_samples(self, X, y, mask, model):
        """Relabels samples identified as noisy using model predictions."""
        y_cleaned = y.copy()
        if np.any(mask):
            # Train on 'clean' part
            model.fit(X[~mask], y[~mask])
            # Predict for 'noisy' part
            new_labels = model.predict(X[mask])
            y_cleaned[mask] = new_labels
        return X, y_cleaned

    def weight_samples(self, mask):
        """Assigns lower weights to noisy samples instead of deleting them."""
        weights = np.ones(len(mask))
        weights[mask] = 0.1 # Downweight noisy samples
        return weights
