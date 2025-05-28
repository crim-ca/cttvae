import hydra
from omegaconf import OmegaConf
from omegaconf import DictConfig as Config
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from typing import Tuple 
import logging
import pickle

_log = logging.getLogger(__name__)


def split_dataset(df: pd.DataFrame, target_column, test_size=0.2, random_state=42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    X = df.drop(columns=[target_column])
    y = df[target_column]

    # splitting while preserving the same class proportions
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    # Merge back features and labels for both subsets
    train_data = pd.concat([X_train, y_train], axis=1)
    test_data = pd.concat([X_test, y_test], axis=1)
    return train_data, test_data


def transform(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    X = df.drop(columns=[cfg.dataset.target_column])
    y = df[cfg.dataset.target_column]

    num_cols = list(cfg.dataset.preprocess.num_columns)
    cat_cols = list(cfg.dataset.preprocess.cat_columns)

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
        ],
        remainder='passthrough',
    )

    X_processed = preprocessor.fit_transform(X)

    # Convert the processed data back to a DataFrame
    feature_names = preprocessor.get_feature_names_out()
    X_processed_df = pd.DataFrame(X_processed, columns=feature_names, index=df.index)
    X_processed_df[cfg.dataset.target_column] = y  # Add the target column back
    return X_processed_df


def transform_VIC(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    X = df.drop(columns=[cfg.dataset.target_column])
    y = df[cfg.dataset.target_column]

    binary_cols = ['PoliceReportFiled', 'WitnessPresent']
    for col in binary_cols:
        df[col] = df[col].map({'Yes': 1, 'No': 0})
    
    df['Sex'] = df['Sex'].map({'Male': 1, 'Female': 0})
    df['MaritalStatus'] = df['MaritalStatus'].map({'Married': 1, 'Single': 0})

    # Convert Ordinal Categorical Variables into Numeric Values
    ordinal_mappings = {
        'AgeOfVehicle': {'new': 0, '2 years': 1, '3 years': 2, '4 years': 3, '5 years': 4, '6 years': 5, '7 years': 6, 'more than 7': 7},
        'AgeOfPolicyHolder': {'16 to 17': 0, '18 to 20': 1, '21 to 25': 2, '26 to 30': 3, '31 to 35': 4, '36 to 40': 5, 
                              '41 to 50': 6, '51 to 65': 7, 'over 65': 8},
        'NumberOfCars': {'1 vehicle': 1, '2 vehicles': 2, '3 to 4': 3, '5 to 8': 4, 'more than 8': 5},
        'PastNumberOfClaims': {'none': 0, '1': 1, '2 to 4': 2, 'more than 4': 3},
    }

    # Reverse Mapping for Decoding
    reverse_ordinal_mappings = {col: {v: k for k, v in mapping.items()} for col, mapping in ordinal_mappings.items()}

    for col, mapping in ordinal_mappings.items():
        df[col] = df[col].map(mapping)

    # Label Encoding for Remaining Categorical Variables
    label_enc_cols = ['Month', 'DayOfWeek', 'Make', 'AccidentArea', 'DayOfWeekClaimed', 'MonthClaimed', 
                      'Fault', 'PolicyType', 'VehicleCategory', 'VehiclePrice', 
                      'Days_Policy_Accident', 'Days_Policy_Claim', 'AgentType', 'NumberOfSuppliments', 
                      'AddressChange_Claim', 'BasePolicy']

    label_encoders = {}
    for col in label_enc_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

    # Standardize Numerical Features
    scaler = StandardScaler()
    numeric_cols = ['Age', 'Deductible', 'DriverRating']
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

    # Save Encoding & Scaling Objects
    with open("encoding_mappings.pkl", "wb") as f:
        pickle.dump({'label_encoders': label_encoders, 'ordinal_mappings': ordinal_mappings, 
                     'reverse_ordinal_mappings': reverse_ordinal_mappings, 'scaler': scaler}, f)
    return df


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
    data_path = cfg.paths.clean_data_dir + cfg.dataset.name + ".csv"
    df = pd.read_csv(data_path)

    # preprocessing step
    if cfg.dataset.name == "vehicle_insurance_claim":
        preprocessed_df = transform_VIC(df, cfg)
    else:
        preprocessed_df = transform(df, cfg)

    train_data, test_data = split_dataset(preprocessed_df, cfg, test_size=cfg.dataset.splits.test.size, random_state=cfg.dataset.splits.train.shuffle_seed)

    train_data.to_csv(cfg.paths.processed_data_dir + cfg.dataset.splits.train.path, index=False)
    test_data.to_csv(cfg.paths.processed_data_dir + cfg.dataset.splits.test.path, index=False)


if __name__ == "__main__":
    preprocess_data()