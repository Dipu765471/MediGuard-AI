import pandas as pd
import numpy as np
import os
from typing import Dict, List, Tuple

class DatasetInspector:
    def __init__(self, data_folder="data"):
        self.data_folder = data_folder
        self.datasets = {}
        
    def discover_datasets(self):
        """Discover all CSV files in the data folder"""
        print("🔍 Discovering datasets...")
        
        if not os.path.exists(self.data_folder):
            print(f"❌ Data folder '{self.data_folder}' not found!")
            return {}
        
        csv_files = [f for f in os.listdir(self.data_folder) if f.endswith('.csv')]
        print(f"📁 Found {len(csv_files)} CSV files: {csv_files}")
        
        for csv_file in csv_files:
            file_path = os.path.join(self.data_folder, csv_file)
            try:
                df = pd.read_csv(file_path)
                self.datasets[csv_file] = df
                print(f"\n📊 File: {csv_file}")
                print(f"   Shape: {df.shape}")
                print(f"   Columns: {list(df.columns)}")
                print(f"   Sample data:")
                print(df.head(3).to_string())
                
            except Exception as e:
                print(f"❌ Error loading {csv_file}: {e}")
        
        return self.datasets
    
    def analyze_dataset(self, filename):
        """Analyze a specific dataset in detail"""
        if filename not in self.datasets:
            print(f"❌ Dataset {filename} not found!")
            return None
        
        df = self.datasets[filename]
        print(f"\n🎯 Detailed Analysis: {filename}")
        print("=" * 50)
        
        # Basic info
        print(f"📈 Shape: {df.shape}")
        print(f"🔧 Columns: {len(df.columns)}")
        
        # Data types
        print(f"\n📊 Data Types:")
        print(df.dtypes)
        
        # Missing values
        print(f"\n❓ Missing Values:")
        missing = df.isnull().sum()
        missing = missing[missing > 0]
        if len(missing) > 0:
            print(missing)
        else:
            print("No missing values!")
        
        # Identify potential target columns
        print(f"\n🎯 Potential Target Columns:")
        target_candidates = []
        for col in df.columns:
            col_lower = col.lower()
            if any(keyword in col_lower for keyword in ['disease', 'diagnosis', 'target', 'class', 'outcome', 'result']):
                target_candidates.append(col)
                print(f"   ✅ {col}: {df[col].nunique()} unique values")
        
        # Medical feature analysis
        print(f"\n🩺 Medical Features:")
        medical_keywords = ['age', 'gender', 'bmi', 'glucose', 'insulin', 'homa', 'leptin', 
                           'adiponectin', 'resistin', 'troponin', 'crp', 'cholesterol', 
                           'hdl', 'ldl', 'triglycerides', 'alt', 'ast', 'alp', 'bilirubin',
                           'creatinine', 'urea', 'wbc', 'rbc']
        
        medical_features = []
        for col in df.columns:
            col_lower = col.lower()
            if any(keyword in col_lower for keyword in medical_keywords):
                medical_features.append(col)
                if df[col].dtype in ['int64', 'float64']:
                    stats = df[col].describe()
                    print(f"   ✅ {col}: mean={stats['mean']:.2f}, range=[{stats['min']:.2f}, {stats['max']:.2f}]")
                else:
                    print(f"   ✅ {col}: {df[col].dtype}, {df[col].nunique()} unique values")
        
        return {
            'dataframe': df,
            'target_candidates': target_candidates,
            'medical_features': medical_features,
            'shape': df.shape,
            'missing_values': df.isnull().sum().to_dict()
        }

# Quick analysis function
def quick_analysis(data_folder="data"):
    """Quick analysis of your dataset"""
    inspector = DatasetInspector(data_folder)
    datasets = inspector.discover_datasets()
    
    if not datasets:
        print("❌ No datasets found. Please check your data folder.")
        return
    
    # Analyze the first dataset
    first_file = list(datasets.keys())[0]
    analysis = inspector.analyze_dataset(first_file)
    
    return inspector, analysis

if __name__ == "__main__":
    inspector, analysis = quick_analysis()