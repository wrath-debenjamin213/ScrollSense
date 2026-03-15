import pandas as pd
import numpy as np
import joblib
import sys
import os

def predict_user_risk(user_data=None):
    """
    Predicts psychological risk level for a new user sample.
    """
    model_path = 'models/scrollsense_rf_model.pkl'
    if not os.path.exists(model_path):
        print("Error: Model file not found. Please run 'python src/models.py' first.")
        return

    # Load persistent model and feature list
    data = joblib.load(model_path)
    model = data['model']
    feature_cols = data['features']
    
    # Sample Mock Input (if none provided)
    if user_data is None:
        user_data = {
            'Daily_Social_Media_Hours': 5.5,
            'Post_Frequency': 1,        # Rarely
            'Late_Night_Usage': 4,       # Yes, regularly
            'Morning_Usage_Start': 4,    # Within 15 mins
            'Work_Study_Usage': 4,       # Yes, frequently
            'Purposeless_Checking': 4,   # Very often
            'Delay_Sleep_Usage': 3,      # Often
            'gender_encoded': 1,         # Male
            'Age_Numeric': 1,            # 16-21
            # Reasoning features (Multi-label)
            'Reason_Academic_Learning_purposes': 0,
            'Reason_Chatting_with_friends_or_family': 1,
            'Reason_Content_creation': 0,
            'Reason_Entertainment_Reels_Memes': 1,
            'Reason_News_Information': 0,
            'Reason_Passing_time_Boredom': 1
        }

    # Convert to DataFrame
    input_df = pd.DataFrame([user_data])
    
    # Ensure all required columns exist, fill missing with 0
    for col in feature_cols:
        if col not in input_df.columns:
            input_df[col] = 0
            
    # Reorder columns to match training
    input_df = input_df[feature_cols]
    
    # Prediction
    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]
    classes = model.classes_
    
    print("\n--- ScrollSense Prediction Result ---")
    print(f"Predicted Risk Level: {prediction.upper()}")
    print("Probabilities:")
    for cls, prob in zip(classes, probabilities):
        print(f" - {cls}: {prob:.2f}")
    
    if prediction == 'High':
        print("\nAlert: This user is at high risk of social media addiction or psychological distress.")
    elif prediction == 'Medium':
        print("\nNote: This user shows moderate psychological impact from social media usage.")
    else:
        print("\nSuccess: This user shows low psychological impact from their digital habits.")

if __name__ == "__main__":
    # If users want to run from terminal with dummy data
    predict_user_risk()
