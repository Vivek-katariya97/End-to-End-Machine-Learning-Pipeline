from data_processing import load_data, clean_data, create_features, explore_data
from model_training import split_data, train_models, evaluate_models, get_best_model, save_model
from analysis import analyze_errors, get_feature_importance, print_model_performance
import pandas as pd


def run_pipeline(data_path, target_column):
    print("Starting ML Pipeline...")
    print("="*60)
    
    df = load_data(data_path)
    
    print("\n1. Data Exploration")
    explore_data(df)
    
    print("\n2. Data Cleaning")
    df_clean = clean_data(df)
    
    print("\n3. Feature Engineering")
    X, y = create_features(df_clean, target_column)
    
    print("\n4. Splitting Data")
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    print("\n5. Training Models")
    models = train_models(X_train, y_train)
    
    print("\n6. Evaluating Models")
    results = evaluate_models(models, X_test, y_test)
    print_model_performance(results)
    
    print("\n7. Selecting Best Model")
    best_name, best_metrics = get_best_model(results)
    print(f"\nBest Model: {best_name}")
    print(f"Accuracy: {best_metrics['accuracy']:.4f}")
    
    best_model = models[best_name]
    
    print("\n8. Error Analysis")
    errors = analyze_errors(best_model, X_test, y_test)
    
    print("\n9. Feature Importance")
    feature_imp = get_feature_importance(best_model, X.columns.tolist())
    if feature_imp is not None:
        print("\nTop 5 Important Features:")
        print(feature_imp.head())
    
    print("\n10. Saving Model")
    save_model(best_model)
    
    print("\n" + "="*60)
    print("Pipeline Complete!")


if __name__ == '__main__':
    run_pipeline('data.csv', 'target')
