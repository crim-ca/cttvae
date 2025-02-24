import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

def load_data(file_path):
    return pd.read_csv(file_path)

def preprocess_data(df, target_column="Target"):
    """Handles missing values, encoding and scaling of data"""

    # Separate features and target
    df = df.drop(columns=['Product ID','Failure Type','UDI'])
    for column in df.columns:
        if df[column].dtype == type(object):
            le = LabelEncoder()
            df[column] = le.fit_transform(df[column])
        elif df[column].dtype != object and column != "Target" and column != "Type":
            df[column] = StandardScaler().fit_transform(df[[column]]).flatten()
    
    # X = df.drop(target_column, axis=1)

    return df

if __name__ == "__main__":
    df = load_data("data.csv")
    df = preprocess_data(df)
    print(df.head())