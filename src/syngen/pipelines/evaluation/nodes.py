import logging

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LinearRegression
from sklearn.metrics import max_error, mean_absolute_error, r2_score, roc_auc_score
from collections import Counter
from xgboost import XGBClassifier

# def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> LinearRegression:
#     """Trains the linear regression model.

#     Args:
#         X_train: Training data of independent features.
#         y_train: Training data for price.

#     Returns:
#         Trained model.
#     """
#     regressor = LinearRegression()
#     regressor.fit(X_train, y_train)
#     return regressor


def train_classification_model(df: pd.DataFrame) -> LinearRegression:
    """Trains the catboost model.

    Args:
        X_train: Training data of independent features.
        y_train: Training data for price.

    Returns:
        Trained model.
    """
    target_column = "Target"
    X_train = df.drop(columns=[target_column])
    y_train = df[target_column]
    model = XGBClassifier(verbose=10,
                           iterations=100,
                           loss_function='Logloss',
                           early_stopping_rounds=50,
                           custom_metric=['AUC'])
    
    model.fit(X_train, y_train)
    
    return model


def hyperparameters_tuning(df: pd.DataFrame) -> pd.DataFrame:
    """Tunes the hyperparameters of the model.
    
    Args:
        df: Training data of independent features and target.
    """
    return df

# def evaluate_model(
#     regressor: LinearRegression, X_test: pd.DataFrame, y_test: pd.Series
# ) -> dict[str, float]:
#     """Calculates and logs the coefficient of determination.

#     Args:
#         regressor: Trained model.
#         X_test: Testing data of independent features.
#         y_test: Testing data for price.
#     """
#     y_pred = regressor.predict(X_test)
#     score = r2_score(y_test, y_pred)
#     mae = mean_absolute_error(y_test, y_pred)
#     me = max_error(y_test, y_pred)
#     logger = logging.getLogger(__name__)
#     logger.info("Model has a coefficient R^2 of %.3f on test data.", score)
#     return {"r2_score": score, "mae": mae, "max_error": me}


def evaluate_model(
    xgboost: XGBClassifier, df: pd.DataFrame) -> float:
    """Calculates and logs the coefficient of determination.

    Args:
        xgboost: Trained model.
        df: Testing data
    """
    target_column = 'Target'
    X_test = df.drop(columns=[target_column])
    y_test = df[target_column]
    # For AUC score (binary classification)
    y_pred = xgboost.predict_proba(X_test)[:, 1]  # Probabilities for the positive class
    auc_score = roc_auc_score(y_test, y_pred)
    logger = logging.getLogger(__name__)
    logger.info("Model has a coefficient R^2 of %.3f on test data.", auc_score)
    return auc_score


def calculate_MLE_score(model_real, model_synth, real_test_data) -> float:
    synth_score = evaluate_model(model_synth, real_test_data)
    real_score = evaluate_model(model_real, real_test_data)
    logger = logging.getLogger(__name__)
    logger.info(f"Synthetic model score: {synth_score}")
    logger.info(f"Real model score: {real_score}")
    return synth_score / real_score


def statistical_analysis(real_data, synth_Data):
    pass