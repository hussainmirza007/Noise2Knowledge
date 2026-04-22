import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

class DataManager:
    def __init__(self, seed=42):
        self.seed = seed
        np.random.seed(self.seed)

    def generate_research_dataset(self, n_samples=2000):
        """
        Generates a synthetic but realistic 'Credit Risk' dataset.
        Includes features like Income, Credit Score, Age, Loan Amount, etc.
        """
        X, y = make_classification(
            n_samples=n_samples,
            n_features=10,
            n_informative=7,
            n_redundant=3,
            n_clusters_per_class=2,
            weights=[0.7, 0.3], # Imbalanced class
            flip_y=0.01,
            random_state=self.seed
        )
        
        feature_names = [
            'income', 'credit_score', 'age', 'loan_amount', 
            'years_at_job', 'debt_to_income', 'num_credit_cards',
            'previous_defaults', 'education_level', 'residence_type'
        ]
        
        df = pd.DataFrame(X, columns=feature_names)
        
        # Post-process to make it look real
        df['income'] = (df['income'] * 20000 + 50000).clip(15000, 250000)
        df['credit_score'] = (df['credit_score'] * 100 + 650).clip(300, 850)
        df['age'] = (df['age'] * 15 + 40).clip(18, 80).astype(int)
        
        # Add a sensitive attribute for bias check (e.g., gender-coded)
        df['group_id'] = np.random.choice([0, 1], size=n_samples, p=[0.5, 0.5])
        
        return df, y

    def inject_label_noise(self, y, noise_level=0.1):
        """Randomly flips labels."""
        y_noisy = y.copy()
        n_flip = int(len(y) * noise_level)
        flip_idx = np.random.choice(len(y), size=n_flip, replace=False)
        y_noisy[flip_idx] = 1 - y_noisy[flip_idx]
        return y_noisy, flip_idx

    def inject_outliers(self, df, n_outliers=50):
        """Injects extreme values into features."""
        df_noisy = df.copy()
        outlier_idx = np.random.choice(df.index, size=n_outliers, replace=False)
        
        # Inject outliers into income and credit score
        df_noisy.loc[outlier_idx, 'income'] = df_noisy['income'].max() * 5
        df_noisy.loc[outlier_idx, 'credit_score'] = 10 # Impossible low
        
        return df_noisy, outlier_idx

    def inject_feature_noise(self, df, noise_level=0.05):
        """Adds Gaussian noise to numeric features."""
        df_noisy = df.copy()
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if col != 'group_id':
                std = df[col].std()
                df_noisy[col] += np.random.normal(0, std * noise_level, size=len(df))
        return df_noisy
