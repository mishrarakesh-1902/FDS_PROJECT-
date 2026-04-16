# AI-Based Network Intrusion Detection System using TON_IoT Dataset

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1nSxil_HjdYciUkVeXWtYRFbIlnjihWKs?usp=sharing)

## Overview
This project builds an end-to-end Machine Learning pipeline to detect network intrusions based on the TON_IoT Dataset. It encompasses data preprocessing, exploratory data analysis (EDA), model training (Logistic Regression, Random Forest, XGBoost), and a Streamlit Web Application to simulate real-time packet detection.

## Features
- **Data Preprocessing**: Handling missing values, cleaning categorical variables, encoding, and scaling features.
- **Exploratory Data Analysis**: Visualizing class distributions, attack types, correlation heatmaps, and ROC curves.
- **Model Training**: 
  - Binary Classification: Normal Traffic vs Attack. Best model exported automatically.
  - Multi-class Classification: Determines the precise attack type (e.g., DDoS, backdoor, ransomware).
- **Web Application**: Streamlit-based UI to fetch random packets and evaluate them in real-time.

## File Structure
- `data/`: Contains the dataset (`train_test_network.csv`).
- `eda_plots/`: Auto-generated visualizations.
- `models/`: Saved `.pkl` objects (scaler, label encoders, models).
- `train.py`: Script to train, evaluate, and save models.
- `app.py`: Streamlit User Interface.
- `requirements.txt`: Python package requirements.
- `README.md`: This instruction manual.

## Getting Started

### Prerequisites
Make sure you have Python installed. It is recommended to use a virtual environment.

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Models
Ensure that the dataset is present at `data/train_test_network.csv`. Then run:
```bash
python train.py
```
This script will preprocess the data, generate EDA plots in the `eda_plots/` directory, evaluate 3 models, and export the best models to the `models/` folder. It will take around 30 seconds to a minute depending on your CPU.

### 3. Run the Web Application
Start the Streamlit application:
```bash
streamlit run app.py
```
Your browser should open automatically to `http://localhost:8501`. 

### Using the App
- Note the left sidebar where you can choose between `Information`, `EDA & Metrics`, and `Run Real-time Simulation`.
- Navigate to **Run Real-time Simulation**.
- Click **Fetch Random Packet** to sample a network packet from the traffic data, predict its nature (Normal/Attack), and predict the specific attack type.

## Evaluation
The best performing models were Random Forest and XGBoost. The script evaluated accuracy, precision, recall, F1-Score, and AUC ROC. You can view the visualizations under the `EDA & Metrics` section of the web app or in the `eda_plots/` folder.
