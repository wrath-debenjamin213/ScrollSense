import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

def run_eda(input_path, output_dir):
    df = pd.read_csv(input_path)
    os.makedirs(output_dir, exist_ok=True)
    
    # Premium aesthetics
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams['font.family'] = 'sans-serif'
    
    # 1. SMAS (Addiction Score) Distribution Pie Chart
    plt.figure(figsize=(10, 8))
    counts = df['Risk_Level'].value_counts()
    plt.pie(counts, labels=counts.index, autopct='%1.1f%%', startangle=140, colors=['#FFCA28', '#66BB6A', '#EF5350'])
    plt.title('Social Media Addiction Distribution (SMAS)', fontsize=16, fontweight='bold')
    plt.savefig(os.path.join(output_dir, 'addiction_distribution_pie.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # 2. Daily Time vs Anxiety Score (Research Insight)
    plt.figure(figsize=(10, 6))
    sns.regplot(x='Daily_Social_Media_Hours', y='Anxiety_Score', data=df, 
                scatter_kws={'alpha':0.5, 'color':'#4A90E2'}, line_kws={'color':'red'})
    plt.title('Social Media Time vs. Anxiety Level', fontsize=16, fontweight='bold')
    plt.xlabel('Daily Usage (Hours)', fontsize=12)
    plt.ylabel('Anxiety Score (1-5)', fontsize=12)
    sns.despine()
    plt.savefig(os.path.join(output_dir, 'time_vs_anxiety.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # 3. Age Group vs. Social Media Time
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Age_Group', y='Daily_Social_Media_Hours', data=df, 
                order=['Below 16', '16–21', '22–27', '28–35', '35 and above'], palette='viridis')
    plt.title('Daily Usage Across Different Age Groups', fontsize=16, fontweight='bold')
    plt.ylabel('Avg Daily Hours', fontsize=12)
    plt.xlabel('Age Category', fontsize=12)
    sns.despine()
    plt.savefig(os.path.join(output_dir, 'age_vs_time.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # 4. Correlation Heatmap (Psychological Factors)
    plt.figure(figsize=(12, 10))
    psych_cols = ['Anxiety_Score', 'Loneliness_Score', 'FOMO_Score', 
                  'Sleep_Routine_Impact_Score', 'Focus_Reduction_Score', 'Daily_Social_Media_Hours']
    clean_labels = ['Anxiety', 'Loneliness', 'FOMO', 'Sleep Impact', 'Focus Loss', 'Usage Hours']
    corr = df[psych_cols].corr()
    corr.columns = clean_labels
    corr.index = clean_labels
    
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", center=0, square=True, linewidths=.5)
    plt.title('Psychological Factor Correlation Map', fontsize=16, fontweight='bold', pad=20)
    plt.savefig(os.path.join(output_dir, 'psych_correlation_heatmap.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # 5. Platform Usage Distribution (Pie Chart)
    platform_map = {'Instagram_Hours': 'Instagram', 'YouTube_Hours': 'YouTube', 
                    'Snapchat_Hours': 'Snapchat', 'Reddit_Hours': 'Reddit'}
    platform_usage = []
    labels = []
    for col, name in platform_map.items():
        if col in df.columns:
            total_hours = df[col].sum()
            platform_usage.append(total_hours)
            labels.append(name)
    
    plt.figure(figsize=(10, 8))
    plt.pie(platform_usage, labels=labels, autopct='%1.1f%%', startangle=140, 
            colors=sns.color_palette('flare', len(labels)), wedgeprops={'edgecolor': 'white'})
    plt.title('Platform Usage Distribution', fontsize=16, fontweight='bold')
    plt.savefig(os.path.join(output_dir, 'platform_usage_pie.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Keep original plots for dashboard backwards compatibility
    # Risk distribution percentages
    plt.figure(figsize=(8, 6))
    risk_counts = df['Risk_Level'].value_counts(normalize=True) * 100
    risk_order = ['Healthy', 'Moderate Usage', 'High Addiction']
    risk_data = pd.DataFrame({'Risk_Level': risk_order, 'Percentage': [risk_counts.get(r, 0) for r in risk_order]})
    sns.barplot(x='Risk_Level', y='Percentage', data=risk_data, palette='Set2')
    plt.title('Psychological Impact Distribution', fontsize=16, fontweight='bold')
    plt.ylabel('Percentage of Users (%)')
    plt.savefig(os.path.join(output_dir, 'risk_distribution.png'), dpi=300)
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.histplot(df['Daily_Social_Media_Hours'], bins=8, kde=True, color='#4A90E2', stat="percent")
    plt.ylabel('Percentage of Users (%)')
    plt.savefig(os.path.join(output_dir, 'usage_distribution.png'), dpi=300)
    plt.close()

    print(f"Science-grade EDA visuals saved to {output_dir}")

if __name__ == "__main__":
    run_eda('data/processed_data.csv', 'outputs')
