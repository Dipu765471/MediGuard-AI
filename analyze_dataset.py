import pandas as pd
import numpy as np
import os
from collections import Counter

def analyze_dataset():
    """Analyze the dataset to understand class distribution"""
    print("🔍 Analyzing Dataset Structure")
    print("=" * 40)
    
    # Load dataset
    data_folder = "data"
    csv_files = [f for f in os.listdir(data_folder) if f.endswith('.csv')]
    
    if not csv_files:
        print("❌ No CSV files found!")
        return
    
    filename = csv_files[0]
    file_path = os.path.join(data_folder, filename)
    df = pd.read_csv(file_path)
    
    print(f"📊 Dataset: {filename}")
    print(f"📈 Shape: {df.shape}")
    print(f"🔧 Columns: {list(df.columns)}")
    
    # Find target column
    target_candidates = []
    for col in df.columns:
        col_lower = col.lower()
        if any(keyword in col_lower for keyword in ['disease', 'diagnosis', 'target', 'class', 'outcome']):
            target_candidates.append(col)
    
    if target_candidates:
        target_column = target_candidates[0]
    else:
        target_column = df.columns[-1]
    
    print(f"\n🎯 Target Column: {target_column}")
    
    # Analyze class distribution
    class_distribution = Counter(df[target_column])
    print(f"\n📊 Class Distribution:")
    for class_name, count in class_distribution.items():
        print(f"   {class_name}: {count} samples")
    
    # Identify problematic classes
    problematic_classes = [cls for cls, count in class_distribution.items() if count < 2]
    if problematic_classes:
        print(f"\n⚠️  Problematic Classes (less than 2 samples):")
        for cls in problematic_classes:
            print(f"   {cls}: {class_distribution[cls]} samples")
    
    # Show data types
    print(f"\n📋 Data Types:")
    print(df.dtypes)
    
    # Show first few rows
    print(f"\n👀 First 3 rows:")
    print(df.head(3).to_string())
    
    return df, target_column, class_distribution

if __name__ == "__main__":
    df, target_column, class_distribution = analyze_dataset()