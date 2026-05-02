import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
import joblib
import os

def load_and_preprocess_data(filepath='../data/customer_churn_data.csv'):
    """
    Loads data, handles categorical encoding, scaling, and applies SMOTE.
    """
    print("Loading data...")
    df = pd.read_csv(filepath)
    
    # Drop CustomerID as it's not a useful feature for prediction
    df = df.drop(columns=['CustomerID'])
    
    # Separate features and target
    X = df.drop(columns=['Churn'])
    y = df['Churn']
    
    # Label Encode Target
    le = LabelEncoder()
    y = le.fit_transform(y)
    
    # Categorical and Numerical Columns
    categorical_cols = X.select_dtypes(include=['object']).columns
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns
    
    # One-Hot Encode Categorical Columns
    X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Feature Scaling
    scaler = StandardScaler()
    X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
    X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])
    
    print(f"Original training shape: {X_train.shape}")
    print(f"Original target distribution: \n{pd.Series(y_train).value_counts(normalize=True)}")
    
    # Apply SMOTE to address class imbalance
    print("Applying SMOTE...")
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    
    print(f"Resampled training shape: {X_train_res.shape}")
    print(f"Resampled target distribution: \n{pd.Series(y_train_res).value_counts(normalize=True)}")
    
    # Save the scaler, encoder, and feature names for later use (e.g., in Streamlit app)
    os.makedirs('../models', exist_ok=True)
    joblib.dump(scaler, os.path.join(os.path.dirname(__file__), '..', 'models', 'scaler.pkl'))
    joblib.dump(le, os.path.join(os.path.dirname(__file__), '..', 'models', 'label_encoder.pkl'))
    
    # Save processed columns so we can align new data
    joblib.dump(list(X.columns), os.path.join(os.path.dirname(__file__), '..', 'models', 'feature_columns.pkl'))
    
    return X_train_res, X_test, y_train_res, y_test

if __name__ == "__main__":
    filepath = os.path.join(os.path.dirname(__file__), '..', 'data', 'customer_churn_data.csv')
    X_train, X_test, y_train, y_test = load_and_preprocess_data(filepath)
    print("Preprocessing completed successfully.")
