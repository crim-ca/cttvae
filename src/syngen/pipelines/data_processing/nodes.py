import logging
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
# from pyspark.sql import Column
# from pyspark.sql import DataFrame as SparkDataFrame
# from pyspark.sql.functions import regexp_replace
# from pyspark.sql.types import DoubleType


# def _is_true(x: Column) -> Column:
#     return x == "t"


# def _parse_percentage(x: Column) -> Column:
#     x = regexp_replace(x, "%", "")
#     x = x.cast("float") / 100
#     return x


# def _parse_money(x: Column) -> Column:
#     x = regexp_replace(x, "[$£€]", "")
#     x = regexp_replace(x, ",", "")
#     x = x.cast(DoubleType())
#     return x

logger = logging.getLogger(__name__)


def split_dataset(df: pd.DataFrame, test_size=0.2, random_state=42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the dataset 80/20 into training and testing datasets while preserving the class proportions.

    Args:
        df: Raw data.
        test_size (float): The proportion of the dataset to include in the test split (default: 0.2).
        random_state (int): Random seed for reproducibility (default: 42).
    Returns:
        2 subsets of the data: train and test datasets.
    """

    target_column = "Target"
    X = df.drop(columns=[target_column])
    y = df[target_column]

    # splitting while preserving the same class proportions
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    # Combine features and labels for train and test sets
    train_data = pd.concat([X_train, y_train], axis=1)
    test_data = pd.concat([X_test, y_test], axis=1)
    return train_data, test_data


def preprocess_ccfd(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocesses the data for Credit Card Fraud Default.

    Args:
        df: Raw data.
    Returns:
        Preprocessed data, with `company_rating` converted to a float and
        `iata_approved` converted to boolean.
    """

    # TODO
    return df


def preprocess_pm(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocesses the data for Credit Card Fraud Default.

    Args:
        df: Raw data.
    Returns:
        Preprocessed data, with `company_rating` converted to a float and
        `iata_approved` converted to boolean.
    """

    # TODO
    return df


def preprocess_mpm(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocesses the data for Machine Predictive Maintenance.

    Args:
        df: Raw data.
    Returns:
        Preprocessed data, with `company_rating` converted to a float and
        `iata_approved` converted to boolean.
    """

    # TODO
    # df = df.drop(columns=['Product ID','Failure Type','UDI'])
    X = df.drop(columns=['Target'])
    y = df['Target']

    # preprocessing steps
    preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]),  # Normalize numerical columns
        ('cat', OneHotEncoder(), ['Type'])  # One-hot encode the 'Type' column
    ],
    remainder='drop'  # Drop any columns not explicitly transformed
    )

    # Apply preprocessing
    X_processed = preprocessor.fit_transform(X)

    # Convert the processed data back to a DataFrame
    feature_names = preprocessor.get_feature_names_out()
    X_processed_df = pd.DataFrame(X_processed, columns=feature_names)
    X_processed_df['Target'] = y # add labels again
    return X_processed_df


def preprocess_cardio(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocesses the data for Credit Card Fraud Default.

    Args:
        df: Raw data.
    Returns:
        Preprocessed data, with `company_rating` converted to a float and
        `iata_approved` converted to boolean.
    """

    # TODO
    return df


def preprocess_statlog_german(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocesses the data for Credit Card Fraud Default.

    Args:
        df: Raw data.
    Returns:
        Preprocessed data, with `company_rating` converted to a float and
        `iata_approved` converted to boolean.
    """

    # TODO
    return df


def preprocess_default_cc_clients(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocesses the data for Credit Card Fraud Default.

    Args:
        df: Raw data.
    Returns:
        Preprocessed data, with `company_rating` converted to a float and
        `iata_approved` converted to boolean.
    """

    # TODO
    return df


def preprocess_cm(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocesses the data for Credit Card Fraud Default.

    Args:
        df: Raw data.
    Returns:
        Preprocessed data, with `company_rating` converted to a float and
        `iata_approved` converted to boolean.
    """

    # TODO
    return df


def preprocess_ic(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocesses the data for Credit Card Fraud Default.

    Args:
        df: Raw data.
    Returns:
        Preprocessed data, with `company_rating` converted to a float and
        `iata_approved` converted to boolean.
    """

    # TODO
    return df


def preprocess_vic(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocesses the data for Credit Card Fraud Default.

    Args:
        df: Raw data.
    Returns:
        Preprocessed data, with `company_rating` converted to a float and
        `iata_approved` converted to boolean.
    """

    # TODO
    return df






