import pandas as pd
import numpy as np
import os

def clean_data(input_path, output_path):
    # Load dataset
    df = pd.read_csv(input_path)
    
    # Define Column Rename Mapping
    column_mapping = {
        '2. What is your age group?': 'Age_Group',
        '3. What best describes your current occupation?': 'Occupation',
        '4. What is your gender? ': 'Gender',
        '9. On average, how much time do you spend on social media per day?': 'Daily_Social_Media_Hours',
        '10. How often do you post content on social media?': 'Post_Frequency',
        '11. Do you usually use social media late at night (after 11 PM)?': 'Late_Night_Usage',
        '12. What do you mainly use social media for? (Multiple selection allowed)': 'Main_Usage_Reasons',
        '13. How soon do you usually start using social media after waking up?': 'Morning_Usage_Start',
        '14. Do you use social media during work, classes, or study time?': 'Work_Study_Usage',
        '15. How often do you check social media without any specific purpose?': 'Purposeless_Checking',
        '16. Do you often use social media to delay going to sleep?': 'Delay_Sleep_Usage',
        '17. I feel confident about myself after using social media. (Scale 1–5)': 'Self_Confidence_Score',
        '18. Using social media makes me feel anxious or mentally restless. (Scale 1–5)': 'Anxiety_Score',
        '19. My overall mood is negatively affected after long social media use. (Scale 1–5)': 'Mood_Impact_Score',
        '20. I feel like I am missing out when I see others’ activities or achievements. (Scale 1–5)': 'FOMO_Score',
        '21. Even after using social media, I feel lonely or emotionally disconnected. (Scale 1–5)': 'Loneliness_Score',
        '22. Social media motivates me to be productive or improve myself. (Scale 1–5)': 'Motivation_Score',
        '23. I use social media to avoid important tasks or responsibilities. (Scale 1–5)': 'Task_Avoidance_Score',
        '24. I open social media apps without consciously deciding to do so. (Scale 1–5)': 'Unconscious_Usage_Score',
        '25. My ability to focus on studies or work has reduced due to social media usage. (Scale 1–5)': 'Focus_Reduction_Score',
        '26. Using social media late at night negatively affects my sleep routine. (Scale 1–5)': 'Sleep_Routine_Impact_Score',
        '5. On average, how much time do you spend on Instagram per day?': 'Instagram_Hours',
        '6. On average, how much time do you spend on YouTube per day?': 'YouTube_Hours',
        '7. On average, how much time do you spend on Snapchat per day?': 'Snapchat_Hours',
        '8. On average, how much time do you spend on Reddit per day?': 'Reddit_Hours'
    }
    
    # 1. Remove PII and Rename Columns
    cols_to_drop = ['Timestamp', '1. Name (Optional)']
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
    df = df.rename(columns=column_mapping)
    
    # 2. Map Time Ranges to Numerical Values (midpoints)
    time_mapping = {
        'Less than 1 hour': 0.5,
        'Less than 30 minutes': 0.25,
        '30 minutes – 1 hour': 0.75,
        '1–3 hours': 2.0,
        '3–5 hours': 4.0,
        '5–7 hours': 6.0,
        'More than 7 hours': 8.5,
        'More than 3 hours': 4.5,
        'I do not use this platform': 0.0,
        'Never': 0.0
    }
    
    time_cols = ['Daily_Social_Media_Hours', 'Instagram_Hours', 'YouTube_Hours', 'Snapchat_Hours', 'Reddit_Hours']
    for col in time_cols:
        if col in df.columns:
            df[col] = df[col].map(time_mapping).fillna(0)
            df[col] = df[col].clip(0, 15)
            
    # 3. Handle categorical frequency responses
    freq_mapping = {
        'Never': 0, 'Rarely': 1, 'Sometimes': 2, 'Often': 3, 'Very often': 4,
        'Yes, very often': 4, 'Yes, regularly': 4, 'Yes, frequently': 4,
        'Within 5 minutes': 5, 'Within 15 minutes': 4, 'Within 30 minutes': 3,
        'After 1 hour or more': 1, 'I don’t usually check social media in the morning': 0
    }
    
    freq_cols = ['Post_Frequency', 'Late_Night_Usage', 'Morning_Usage_Start', 'Work_Study_Usage', 'Purposeless_Checking', 'Delay_Sleep_Usage']
    for col in freq_cols:
        if col in df.columns:
            df[col] = df[col].map(freq_mapping).fillna(2)
            
    # 4. Multi-label Parsing (Usage Reasons)
    if 'Main_Usage_Reasons' in df.columns:
        reasons_dummy = df['Main_Usage_Reasons'].str.get_dummies(sep=', ')
        reasons_dummy.columns = ['Reason_' + c.replace(' / ', '_').replace(' ', '_') for c in reasons_dummy.columns]
        df = pd.concat([df, reasons_dummy], axis=1)
        
    # 5. Demographic Encoding
    if 'Age_Group' in df.columns:
        age_map = {'Below 16': 0, '16–21': 1, '22–27': 2, '28–35': 3, '35 and above': 4}
        df['Age_Numeric'] = df['Age_Group'].map(age_map).fillna(1)
        
    # 6. Psychological Assessment Mapping (Scale 1-5)
    psych_cols = [
        'Self_Confidence_Score', 'Anxiety_Score', 'Mood_Impact_Score', 'FOMO_Score', 
        'Loneliness_Score', 'Motivation_Score', 'Task_Avoidance_Score', 
        'Unconscious_Usage_Score', 'Focus_Reduction_Score', 'Sleep_Routine_Impact_Score'
    ]
    for col in psych_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(3)
        
    # 7. SMAS (Social Media Addiction Score) - Range 0-5
    # Logic: Time spent, habitual checking, procrastination, late night, sleep impact
    df['SMAS'] = (
        (df['Daily_Social_Media_Hours'] / 2) + 
        (df['Purposeless_Checking'] * 0.5) + 
        (df['Task_Avoidance_Score'] * 0.5) + 
        (df['Late_Night_Usage'] * 0.25) + 
        (df['Sleep_Routine_Impact_Score'] * 0.25)
    ) / 2.5
    df['SMAS'] = df['SMAS'].clip(0, 5)

    # 8. SMPI (Social Media Psychological Impact Index) - Range 0-5
    # Formula: SMPI = 0.3*Anxiety + 0.2*Loneliness + 0.2*Sleep + 0.2*Focus + 0.1*FOMO
    df['SMPI'] = (
        0.3 * df['Anxiety_Score'] + 
        0.2 * df['Loneliness_Score'] + 
        0.2 * df['Sleep_Routine_Impact_Score'] + 
        0.2 * df['Focus_Reduction_Score'] + 
        0.1 * df['FOMO_Score']
    )
    df['SMPI'] = df['SMPI'].clip(0, 5)

    # 9. Final Risk Categorization (Research-grade)
    def categorize_risk(smas):
        if smas < 2.0: return 'Healthy'
        elif smas < 3.5: return 'Moderate Usage'
        else: return 'High Addiction'
        
    df['Risk_Level'] = df['SMAS'].apply(categorize_risk)
    
    # Save processed data
    df.to_csv(output_path, index=False)
    print(f"Upgrade Preprocessing complete. SMAS and SMPI indices implemented.")
    print(df['Risk_Level'].value_counts())

if __name__ == "__main__":
    os.makedirs('data', exist_ok=True)
    clean_data('data/raw_data.csv', 'data/processed_data.csv')
