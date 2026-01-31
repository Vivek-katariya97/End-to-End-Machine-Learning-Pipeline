import streamlit as st
import pandas as pd
import numpy as np
from model_training import load_model
from analysis import get_feature_importance


st.set_page_config(page_title="ML Model Demo", layout="wide")

st.title("Machine Learning Model Predictions")
st.write("Simple interface to test model predictions")


@st.cache_resource
def load_trained_model():
    try:
        model = load_model('best_model.pkl')
        return model
    except:
        st.error("Model file not found. Please train the model first.")
        return None


model = load_trained_model()

if model:
    st.sidebar.header("Model Information")
    st.sidebar.write(f"Model Type: {type(model).__name__}")
    
    st.header("Make Predictions")
    
    col1, col2 = st.columns(2)
    
    with col1:
        feature_1 = st.number_input("Feature 1", value=0.0)
        feature_2 = st.number_input("Feature 2", value=0.0)
    
    with col2:
        feature_3 = st.number_input("Feature 3", value=0.0)
        feature_4 = st.number_input("Feature 4", value=0.0)
    
    if st.button("Predict"):
        input_data = np.array([[feature_1, feature_2, feature_3, feature_4]])
        
        prediction = model.predict(input_data)
        
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(input_data)
            
            st.success(f"Prediction: {prediction[0]}")
            
            st.write("Prediction Probabilities:")
            prob_df = pd.DataFrame(
                probabilities,
                columns=[f"Class {i}" for i in range(probabilities.shape[1])]
            )
            st.dataframe(prob_df)
        else:
            st.success(f"Prediction: {prediction[0]}")
    
    st.header("Model Insights")
    
    if hasattr(model, 'feature_importances_'):
        st.subheader("Feature Importance")
        
        feature_names = [f"Feature {i+1}" for i in range(len(model.feature_importances_))]
        importance_df = get_feature_importance(model, feature_names)
        
        if importance_df is not None:
            st.bar_chart(importance_df.set_index('feature')['importance'])
            st.dataframe(importance_df)

else:
    st.warning("Please run the training pipeline first to generate the model.")
