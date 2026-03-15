import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
import os
import joblib

def build_models(input_path, output_dir):
    df = pd.read_csv(input_path)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    # 1. K-Means Clustering for Behavior Patterns
    cluster_features = ['Daily_Social_Media_Hours', 'Late_Night_Usage', 
                        'Purposeless_Checking', 'SMPI']
    
    X_cluster = df[cluster_features]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_cluster)
    
    # Elbow Method
    wcss = []
    for i in range(1, 11):
        kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        wcss.append(kmeans.inertia_)
    
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, 11), wcss, marker='o', linestyle='--')
    plt.title('Elbow Method (Cluster Optmization)')
    plt.savefig(os.path.join(output_dir, 'elbow_method.png'), dpi=300)
    plt.close()
    
    # Final K-Means with justified K=3
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df['Cluster_ID'] = kmeans.fit_predict(X_scaled)
    
    # Map Cluster ID to Descriptive Labels (Logic based on mean SMAS/Hours)
    cluster_means = df.groupby('Cluster_ID')['Daily_Social_Media_Hours'].mean().sort_values()
    id_map = {
        cluster_means.index[0]: 'Casual Users',
        cluster_means.index[1]: 'Heavy Entertainment Users',
        cluster_means.index[2]: 'Addicted Users'
    }
    df['Behavioral_Pattern'] = df['Cluster_ID'].map(id_map)

    # 2. Classification Refinement
    df_encoded = df.copy()
    if 'Gender' in df_encoded.columns:
        df_encoded['gender_encoded'] = df_encoded['Gender'].astype('category').cat.codes
        
    reason_cols = [c for c in df.columns if c.startswith('Reason_')]
    feature_cols = ['Daily_Social_Media_Hours', 'Late_Night_Usage', 'Morning_Usage_Start', 
                    'Work_Study_Usage', 'Purposeless_Checking', 'Delay_Sleep_Usage', 
                    'gender_encoded', 'Age_Numeric'] + reason_cols
    
    X = df_encoded[feature_cols]
    y = df_encoded['Risk_Level']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    
    # Save Model for Inference
    model_data = {
        'model': rf,
        'features': feature_cols,
        'id_map': id_map,
        'scaler': scaler,
        'cluster_features': cluster_features
    }
    joblib.dump(model_data, 'models/scrollsense_rf_model.pkl')
    
    # Visual validation
    cm = confusion_matrix(y_test, y_pred, labels=['Healthy', 'Moderate Usage', 'High Addiction'])
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=True, yticklabels=True)
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'))
    plt.close()
    
    # Save final results
    df.to_csv('data/final_results.csv', index=False)
    print("Models updated with Behavioral Patterns.")

if __name__ == "__main__":
    build_models('data/processed_data.csv', 'outputs')
