import xgboost as xgb
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import joblib
import os
import json
import shap
import matplotlib.pyplot as plt

from preprocessing import load_and_preprocess_data

def train_and_evaluate_model():
    """
    Trains the XGBoost model on the preprocessed data, evaluates it,
    and saves the model and metrics.
    """
    print("Loading data for training...")
    filepath = os.path.join(os.path.dirname(__file__), '..', 'data', 'customer_churn_data.csv')
    X_train, X_test, y_train, y_test = load_and_preprocess_data(filepath)
    
    print("Training XGBoost Classifier...")
    # Initialize XGBoost Classifier with some robust parameters
    model = xgb.XGBClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    
    # Train the model
    model.fit(X_train, y_train)
    
    print("Evaluating Model...")
    # Predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # Calculate Metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_prob)
    }
    
    print(f"Metrics: {metrics}")
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Save Model
    print("Saving model...")
    os.makedirs('../models', exist_ok=True)
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'xgboost_model.pkl')
    joblib.dump(model, model_path)
    
    # Save Metrics
    metrics_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f)
        
    print("Saving SHAP Explainer...")
    # Calculate SHAP values for the test set
    explainer = shap.TreeExplainer(model)
    
    # We only take a subset of test data for the explainer to save space/time if needed, 
    # but here we can just create the explainer object and save it
    explainer_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'shap_explainer.pkl')
    joblib.dump(explainer, explainer_path)
    
    print("Model Training and Evaluation Completed!")
    return model, metrics, cm

if __name__ == "__main__":
    train_and_evaluate_model()
