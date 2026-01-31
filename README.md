# End-to-End Machine Learning Pipeline

A complete ML pipeline demonstrating data processing, model training, evaluation, and deployment.

## Project Structure

```
├── data_processing.py   # Data cleaning and feature engineering
├── model_training.py    # Train and compare ML models
├── analysis.py          # Error analysis and feature importance
├── app.py              # Streamlit interface
├── pipeline.py         # Main pipeline script
├── data.csv            # Sample dataset
└── requirements.txt
```

## Features

- **Data Processing**: Cleaning, EDA, feature engineering
- **Model Training**: Logistic Regression, Decision Tree, Random Forest
- **Evaluation**: Accuracy, Precision, Recall, F1 Score
- **Analysis**: Error analysis and feature importance
- **Demo Interface**: Streamlit app for predictions

## Usage

Install dependencies:
```bash
pip install -r requirements.txt
```

Run the pipeline:
```bash
python pipeline.py
```

Launch Streamlit app:
```bash
streamlit run app.py
```

## Pipeline Steps

1. Load and explore data
2. Clean data (handle missing values, duplicates)
3. Feature engineering (normalization)
4. Split train/test data
5. Train multiple models
6. Evaluate and compare models
7. Select best model
8. Analyze errors
9. Check feature importance
10. Save best model

## Models Compared

- Logistic Regression
- Decision Tree
- Random Forest

## Author

Built to demonstrate end-to-end ML workflow and model deployment.
