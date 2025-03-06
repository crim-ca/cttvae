import hydra
from omegaconf import OmegaConf
from omegaconf import DictConfig as Config
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from typing import Tuple 

import logging

_log = logging.getLogger(__name__)


def transform(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    X = df.drop(columns=[cfg.dataset.target_column])
    y = df[cfg.dataset.target_column]

    num_cols = list(cfg.dataset.preprocess.num_columns)
    cat_cols = list(cfg.dataset.preprocess.cat_columns)

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(), cat_cols)
        ],
        remainder='drop'  # Drop any columns not explicitly transformed
    )

    X_processed = preprocessor.fit_transform(X)

    # Convert the processed data back to a DataFrame
    feature_names = preprocessor.get_feature_names_out()
    X_processed_df = pd.DataFrame(X_processed, columns=feature_names)
    X_processed_df[cfg.dataset.target_column] = y  # Add the target column back
    return X_processed_df


def split_dataset(df: pd.DataFrame, cfg: Config, test_size=0.2, random_state=42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    X = df.drop(columns=[cfg.dataset.target_column])
    y = df[cfg.dataset.target_column]

    # splitting while preserving the same class proportions
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    # Merge back features and labels for both subsets
    train_data = pd.concat([X_train, y_train], axis=1)
    test_data = pd.concat([X_test, y_test], axis=1)
    return train_data, test_data


@hydra.main(version_base=None, config_path='../conf', config_name="datagen")
def preprocess_data(cfg:Config) -> None:
    # Load the dataset from the specified path
    data_path = cfg.paths.processed_data_dir + cfg.dataset.name + ".csv" # cfg.paths.data_dir + cfg.dataset.splits.train.path.split('/')[-1] 
    df = pd.read_csv(data_path)

    # Preprocess the data using the preprocessing function
    preprocessed_df = transform(df, cfg)

    # Split the data using the configured test size
    train_data, test_data = split_dataset(preprocessed_df, cfg, test_size=cfg.dataset.splits.test.size, random_state=cfg.dataset.splits.train.shuffle_seed)

    # Log the shapes of the datasets
    _log.info(f"Training Data Shape: {train_data.shape}")
    _log.info(f"Testing Data Shape: {test_data.shape}")

    # Further processing or saving the data as needed
    train_data.to_csv(cfg.dataset.splits.train.path, index=False)
    test_data.to_csv(cfg.dataset.splits.test.path, index=False)


if __name__ == "__main__":
    preprocess_data()