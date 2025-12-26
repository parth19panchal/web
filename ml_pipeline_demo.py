import pandas as pd
import numpy as np
try:
    import xgboost as xgb
    from sklearn.model_selection import train_test_split
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline
    from sklearn.metrics import classification_report
    import shap
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Please install required packages: pip install pandas numpy xgboost scikit-learn imbalanced-learn shap")
    exit(1)

def train_and_explain_model(data_path='business_credit_data.csv'):
    print(f"Loading data from {data_path}...")
    try:
        df = pd.read_csv(data_path)
    except FileNotFoundError:
        print("Data file not found. Please run generate_data.py first.")
        return

    # Features and Target
    X = df.drop(columns=['business_id', 'default_flag'])
    y = df['default_flag']
    
    print("Pre-processing: One-Hot Encoding categorical variables...")
    X = pd.get_dummies(X, columns=['repayment_history'], drop_first=True)
    
    print("\nSplitting data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Initializing Pipeline (Select features -> SMOTE -> XGBoost)...")
    # Note: SMOTE should be applied only to training data
    model_pipeline = Pipeline([
        ('smote', SMOTE(random_state=42)),
        ('xgb', xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42))
    ])
    
    print("Training model...")
    model_pipeline.fit(X_train, y_train)
    
    print("Evaluating model...")
    y_pred = model_pipeline.predict(X_test)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # SHAP Explainability
    print("\nGenerating SHAP explanations...")
    trained_model = model_pipeline.named_steps['xgb']
    
    # SHAP requires the transformed input if previous steps transformed it.
    # SMOTE only resamples, doesn't change feature columns structure, so X_test columns match.
    # However, we must ensure column order matches what XGB saw. 
    # Since SMOTE preserves columns, this should be fine.
    
    explainer = shap.Explainer(trained_model)
    shap_values = explainer(X_test)
    
    # Show example for the first rejected case in test set (if any)
    preds = model_pipeline.predict(X_test)
    rejected_indices = np.where(preds == 1)[0]
    
    if len(rejected_indices) > 0:
        idx = rejected_indices[0]
        print(f"\nAnalysis for Test Record #{idx} (Predicted Default):")
        # Get feature importance for this instance
        # shap_values[idx].values contains impact of each feature
        # shap_values[idx].data contains the actual feature values
        
        feature_names = X_test.columns.tolist()
        values = shap_values[idx].values
        
        # Sort by impact (positive values pushing towards class 1 'Default')
        impact_indices = np.argsort(-values)[:3]
        
        print("Top 3 Reasons for Risk:")
        for i in impact_indices:
            feat = feature_names[i]
            impact = values[i]
            val = X_test.iloc[idx][feat]
            print(f" - {feat} = {val} (Impact: {impact:.2f})")
    else:
        print("No defaults predicted in test set to analyze.")

if __name__ == "__main__":
    train_and_explain_model()
