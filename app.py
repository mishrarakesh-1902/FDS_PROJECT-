import streamlit as st
import pandas as pd
import numpy as np
import joblib
import time
import matplotlib.pyplot as plt
import seaborn as sns
import os

st.set_page_config(page_title="Intrusion Detection System", page_icon="🛡️", layout="wide")

st.title("🛡️ AI-Based Network Intrusion Detection System")
st.markdown("### TON_IoT Dataset | Real-time traffic monitoring simulation")

# Load Models
@st.cache_resource
def load_models():
    model = joblib.load('models/best_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    encoders = joblib.load('models/encoders.pkl')
    features = joblib.load('models/features.pkl')
    try:
        multi_model = joblib.load('models/multi_model.pkl')
        type_encoder = joblib.load('models/type_encoder.pkl')
    except Exception as e:
        multi_model, type_encoder = None, None
    return model, scaler, encoders, features, multi_model, type_encoder

try:
    model, scaler, encoders, feature_names, multi_model, type_encoder = load_models()
except FileNotFoundError:
    st.error("Models not found! Please run `python train.py` first to generate models.")
    st.stop()

# Helper function for Prediction
def predict_traffic(input_data):
    # Scale user input
    input_scaled = scaler.transform(input_data)
    
    # Binary Prediction
    pred = model.predict(input_scaled)[0]
    prob = model.predict_proba(input_scaled)[0]
    
    # Multiclass Prediction (if attack)
    attack_type = "None"
    if pred == 1 and multi_model is not None:
        type_pred = multi_model.predict(input_scaled)[0]
        attack_type = type_encoder.inverse_transform([type_pred])[0]
        
    return pred, prob, attack_type

# Sidebar for controls
st.sidebar.header("Options")
choice = st.sidebar.radio("Input Method", ["Run Real-time Simulation", "EDA & Metrics", "Information"])

if choice == "Information":
    st.markdown("""
    This project uses Machine Learning algorithms (Logistic Regression, Random Forest, XGBoost) to predict Network Intrusions 
    from the TON_IoT Dataset.
    
    * **Normal Traffic** is classified as 0.
    * **Attacks** are classified as 1 (Backdoor, DDoS, Injection, XSS, etc.).
    
    Choose an option from the sidebar to visualize metrics or run a simulation.
    """)

elif choice == "EDA & Metrics":
    st.subheader("Exploratory Data Analysis and Model Evaluation")
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Class Distribution**")
        if os.path.exists('eda_plots/class_distribution.png'):
            st.image('eda_plots/class_distribution.png')
        else:
            st.warning("Plot not found.")
            
        st.markdown("**Model ROC Curve**")
        if os.path.exists('eda_plots/roc_curve.png'):
            st.image('eda_plots/roc_curve.png')

    with col2:
        st.markdown("**Top 15 Feature Importances**")
        if os.path.exists('eda_plots/feature_importance.png'):
            st.image('eda_plots/feature_importance.png')
        
        st.markdown("**Attack Types**")
        if os.path.exists('eda_plots/attack_types.png'):
            st.image('eda_plots/attack_types.png')

elif choice == "Run Real-time Simulation":
    st.subheader("Live Network Traffic Simulation")
    
    # Ensure there is some data to sample from
    @st.cache_data
    def load_sample_data():
        df = pd.read_csv('data/train_test_network.csv')
        # Apply the exact same preprocessing for sample generation
        cols_to_drop = [
            'src_ip', 'dst_ip', 'dns_query', 'ssl_subject', 'ssl_issuer', 
            'http_uri', 'http_user_agent', 'http_orig_mime_types', 'http_resp_mime_types', 
            'weird_name', 'weird_addl', 'weird_notice', 'http_method', 'http_version',
            'ssl_version', 'ssl_cipher', 'ssl_resumed', 'ssl_established', 
            'dns_AA', 'dns_RD', 'dns_RA', 'dns_rejected', 'http_trans_depth',
            'type', 'label'
        ]
        true_labels = df['label'].copy()
        true_types = df['type'].copy()
        
        df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
        
        # Fill nans
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].fillna('-'); 
            else:
                df[col] = df[col].fillna(0)
                
        # Encode with existing encodings
        for col in encoders:
            # Handle unseen labels by mapping them or letting it pass (simplistically replacing here if unseen)
            # Safe transform:
            d = dict(zip(encoders[col].classes_, encoders[col].transform(encoders[col].classes_)))
            df[col] = df[col].astype(str).map(d).fillna(-1).astype(int)
            
        return df, true_labels, true_types

    try:
        sample_df, labels, types = load_sample_data()
    except Exception as e:
        st.error(f"Could not load data for simulation. {e}")
        st.stop()

    if st.button("Fetch Random Packet"):
        with st.spinner("Intercepting network packet..."):
            time.sleep(0.5)
            # Pick a random row
            idx = np.random.randint(0, len(sample_df))
            row = pd.DataFrame(sample_df.iloc[idx]).T
            actual_label = labels.iloc[idx]
            actual_type = types.iloc[idx]
            
            # Predict
            pred, prob, attack_type = predict_traffic(row)
            
            st.markdown("### Packet Information")
            st.json(row.to_dict(orient="records")[0])
            
            st.markdown("### Detection Result")
            if pred == 0:
                st.success(f"✅ NORMAL TRAFFIC DETECTED (Confidence: {prob[0]*100:.2f}%)")
            else:
                st.error(f"🚨 ATTACK DETECTED! (Confidence: {prob[1]*100:.2f}%)")
                st.warning(f"Predicted Attack Type: **{attack_type}** / Actual: {actual_type}")
                
            st.markdown("---")
            st.markdown(f"*Ground Truth -> Label: {actual_label}, Type: {actual_type}*")
