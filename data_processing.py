import pandas as pd
import numpy as np


def load_data(filepath):
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} rows")
    return df


def clean_data(df):
    df_clean = df.copy()
    
    df_clean.drop_duplicates(inplace=True)
    
    for col in df_clean.select_dtypes(include=[np.number]).columns:
        df_clean[col].fillna(df_clean[col].median(), inplace=True)
    
    for col in df_clean.select_dtypes(include=['object']).columns:
        df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)
    
    print(f"Cleaned data: {len(df_clean)} rows")
    return df_clean


def get_basic_stats(df):
    stats = {
        'shape': df.shape,
        'missing_values': df.isnull().sum().sum(),
        'duplicates': df.duplicated().sum(),
        'numeric_columns': len(df.select_dtypes(include=[np.number]).columns)
    }
    return stats


def create_features(df, target_col):
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    numerical_cols = X.select_dtypes(include=[np.number]).columns
    
    for col in numerical_cols:
        mean_val = X[col].mean()
        std_val = X[col].std()
        if std_val > 0:
            X[f'{col}_normalized'] = (X[col] - mean_val) / std_val
    
    return X, y


def explore_data(df):
    print("\nDataset Overview:")
    print(f"Shape: {df.shape}")
    print(f"\nColumn Types:\n{df.dtypes}")
    print(f"\nMissing Values:\n{df.isnull().sum()}")
    print(f"\nBasic Statistics:\n{df.describe()}")
