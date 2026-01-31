import numpy as np
from sklearn.metrics import confusion_matrix
import pandas as pd


def analyze_errors(model, X_test, y_test):
    y_pred = model.predict(X_test)
    
    wrong_predictions = []
    for i in range(len(y_test)):
        if y_pred[i] != y_test.iloc[i]:
            wrong_predictions.append({
                'index': i,
                'actual': y_test.iloc[i],
                'predicted': y_pred[i]
            })
    
    error_rate = len(wrong_predictions) / len(y_test) * 100
    print(f"Error rate: {error_rate:.2f}%")
    print(f"Total errors: {len(wrong_predictions)}")
    
    return wrong_predictions


def get_feature_importance(model, feature_names):
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
        
        feature_imp = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return feature_imp
    else:
        print("Model doesn't support feature importance")
        return None


def get_confusion_matrix(model, X_test, y_test):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    return cm


def print_model_performance(results):
    print("\n" + "="*60)
    print("Model Performance Comparison")
    print("="*60)
    
    for model_name, metrics in results.items():
        print(f"\n{model_name}:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1 Score:  {metrics['f1']:.4f}")
