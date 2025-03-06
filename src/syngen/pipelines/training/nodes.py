import logging

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LinearRegression
from sklearn.metrics import max_error, mean_absolute_error, r2_score, roc_auc_score
from collections import Counter
from xgboost import XGBClassifier


def SMOTE_balancing(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Balances the dataset using SMOTE.

    Args:
        X_train: Training data of independent features.
        y_train: Training data for price.

    Returns:
        Balanced dataset.
    """
    target_column = "Target"
    X_train = df.drop(columns=[target_column])
    y_train = df[target_column]
    counter = Counter(y_train)
    print(counter)
    smote = SMOTE(random_state=42)
    X_train, y_train = smote.fit_resample(X_train, y_train)
    counter = Counter(y_train)
    print(counter)
    X_train = X_train[y_train]
    return X_train
