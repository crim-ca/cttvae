
import pandas as pd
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


def split_dataset(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the dataset 80/20 into training and testing datasets.

    Args:
        data: Raw data.
    Returns:
        Preprocessed data, with `company_rating` converted to a float and
        `iata_approved` converted to boolean.
    """

    # TODO
    train_data = None
    test_data = None
    return train_data, test_data


def preprocess_ccfd(data: pd.DataFrame) -> pd.DataFrame:
    """Preprocesses the data for Credit Card Fraud Default.

    Args:
        data: Raw data.
    Returns:
        Preprocessed data, with `company_rating` converted to a float and
        `iata_approved` converted to boolean.
    """

    # TODO
    return data


def preprocess_mpm(data: pd.DataFrame) -> pd.DataFrame:
    """Preprocesses the data for Machine Predictive Maintenance.

    Args:
        data: Raw data.
    Returns:
        Preprocessed data, with `company_rating` converted to a float and
        `iata_approved` converted to boolean.
    """

    # TODO
    return data


