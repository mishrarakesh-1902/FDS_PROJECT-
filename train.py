import os
import pandas as pd
import numpy as pd_np
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc

def make_dirs():
    os.makedirs('eda_plots', exist_ok=True)
    os.makedirs('models', exist_ok=True)

def eda(df):
    print("Performing EDA...")
    print(f"Dataset Shape: {df.shape}")
    print("Data Types:\n", df.dtypes.head())
    
    # 1. Class Distribution
    plt.figure(figsize=(6,4))
    sns.countplot(data=df, x='label', palette='Set2')
    plt.title("Class Distribution (0: Normal, 1: Attack)")
    plt.savefig('eda_plots/class_distribution.png')
    plt.close()
    
    # 2. Attack Types Distribution
    plt.figure(figsize=(10,5))
    sns.countplot(data=df, y='type', order=df['type'].value_counts().index, palette='viridis')
    plt.title("Attack Type Distribution")
    plt.savefig('eda_plots/attack_types.png')
    plt.close()
    
    # 3. Correlation Heatmap (only numeric features)
    numeric_df = df.select_dtypes(include=[np.number])
    plt.figure(figsize=(12,10))
    corr = numeric_df.corr()
    sns.heatmap(corr, cmap='coolwarm', vmin=-1, vmax=1)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig('eda_plots/correlation_heatmap.png')
    plt.close()

def preprocess_data(df):
    print("Preprocessing data...")
    # Drop irrelevant or mostly unique/string columns that aren't useful without NLP
    cols_to_drop = [
        'src_ip', 'dst_ip', 'dns_query', 'ssl_subject', 'ssl_issuer', 
        'http_uri', 'http_user_agent', 'http_orig_mime_types', 'http_resp_mime_types', 
        'weird_name', 'weird_addl', 'weird_notice', 'http_method', 'http_version',
        'ssl_version', 'ssl_cipher', 'ssl_resumed', 'ssl_established', 
        'dns_AA', 'dns_RD', 'dns_RA', 'dns_rejected', 'http_trans_depth',
        'type' # Multi-class target dropped for binary classification but can be kept if needed. We'll separate it.
    ]
    
    # Keep the 'type' column separate for multi-class target
    y_multiclass = df['type'].copy()
    y_binary = df['label'].copy()
    
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns] + ['label'])
    
    # Fill any remaining NaNs with '-' if object else 0
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].fillna('-')
        else:
            df[col] = df[col].fillna(0)
    
    # Feature Engineering/Encoding
    encoders = {}
    for col in df.columns:
        if df[col].dtype == object or df[col].dtype.name == 'category':
            le = LabelEncoder()
            # Convert values to string in case mixed types
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
    
    # Scale Data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df)
    X_scaled_df = pd.DataFrame(X_scaled, columns=df.columns)
    
    return X_scaled_df, y_binary, y_multiclass, encoders, scaler

def train_models(X_train, y_train, X_test, y_test):
    print("Training models...")
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, n_jobs=-1),
        "Random Forest": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', n_jobs=-1, random_state=42)
    }
    
    results = {}
    best_model = None
    best_f1 = 0
    best_name = ""
    
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        results[name] = {"Model": model, "Accuracy": acc, "Precision": prec, "Recall": rec, "F1-Score": f1}
        print(f"{name} -> Accuracy: {acc:.4f}, F1: {f1:.4f}")
        
        # Plot Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(5,4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f"Confusion Matrix: {name}")
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.savefig(f'eda_plots/cm_{name.replace(" ", "_")}.png')
        plt.close()
        
        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_name = name
            
    return results, best_name, best_model

def plot_roc_curve(results, X_test, y_test):
    plt.figure(figsize=(8,6))
    for name, data in results.items():
        if hasattr(data["Model"], "predict_proba"):
            y_prob = data["Model"].predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.2f})')
            
    plt.plot([0, 1], [0, 1], 'k--')
    plt.title('ROC Curve')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend(loc="lower right")
    plt.savefig('eda_plots/roc_curve.png')
    plt.close()

def plot_feature_importance(model, feature_names):
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:15] # Top 15
        
        plt.figure(figsize=(10,6))
        plt.title("Top 15 Feature Importances")
        plt.bar(range(15), importances[indices], align="center", color="teal")
        plt.xticks(range(15), [feature_names[i] for i in indices], rotation=45, ha='right')
        plt.xlim([-1, 15])
        plt.tight_layout()
        plt.savefig('eda_plots/feature_importance.png')
        plt.close()

def main():
    make_dirs()
    
    print("Loading dataset...")
    df = pd.read_csv('data/train_test_network.csv')
    
    eda(df)
    
    X, y_binary, y_multiclass, encoders, scaler = preprocess_data(df)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y_binary, test_size=0.2, random_state=42, stratify=y_binary)
    
    results, best_name, best_model = train_models(X_train, y_train, X_test, y_test)
    
    print(f"\nBest Model: {best_name}")
    plot_roc_curve(results, X_test, y_test)
    plot_feature_importance(best_model, X.columns)
    
    print("Saving best model, scaler, and encoders...")
    joblib.dump(best_model, 'models/best_model.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    joblib.dump(encoders, 'models/encoders.pkl')
    joblib.dump(list(X.columns), 'models/features.pkl')
    
    # Train multi-class model as a bonus using the best performing model type (XGBoost or RF)
    print("\nTraining Multi-class Attack Type Predictor (Bonus)...")
    le_type = LabelEncoder()
    y_multi_encoded = le_type.fit_transform(y_multiclass)
    X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(X, y_multi_encoded, test_size=0.2, random_state=42)
    
    # XGBoost is usually fast and accurate
    multi_model = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', n_jobs=-1, random_state=42)
    multi_model.fit(X_train_m, y_train_m)
    print("Multi-class Accuracy:", accuracy_score(y_test_m, multi_model.predict(X_test_m)))
    
    joblib.dump(multi_model, 'models/multi_model.pkl')
    joblib.dump(le_type, 'models/type_encoder.pkl')
    
    print("Process complete! Models and plots saved.")

if __name__ == '__main__':
    main()
