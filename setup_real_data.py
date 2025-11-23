#!/usr/bin/env python3
"""
Quick setup script for MediGuard AI with real data
"""

import os
import sys

def setup_environment():
    """Setup the environment for real data integration"""
    print("🔄 Setting up MediGuard AI with Real Data")
    print("=" * 50)
    
    # Check if data folder exists
    if not os.path.exists("data"):
        print("❌ 'data' folder not found!")
        print("📁 Please create a 'data' folder and place your CSV files there.")
        return False
    
    # Check for CSV files
    csv_files = [f for f in os.listdir("data") if f.endswith('.csv')]
    if not csv_files:
        print("❌ No CSV files found in 'data' folder!")
        print("💾 Please place your medical dataset CSV files in the 'data' folder.")
        return False
    
    print(f"✅ Found {len(csv_files)} CSV files: {csv_files}")
    
    # Test dataset loading
    try:
        from dataset_inspector import quick_analysis
        inspector, analysis = quick_analysis("data")
        
        if analysis:
            print("\n🎯 Dataset Analysis Successful!")
            print(f"   Shape: {analysis['shape']}")
            print(f"   Target candidates: {analysis['target_candidates']}")
            print(f"   Medical features: {len(analysis['medical_features'])}")
            return True
        else:
            return False
            
    except Exception as e:
        print(f"❌ Dataset analysis failed: {e}")
        return False

def train_model():
    """Train the model with real data"""
    print("\n🔄 Training model with real data...")
    try:
        from data_loader import test_with_real_data
        loader, model = test_with_real_data()
        return loader is not None
    except Exception as e:
        print(f"❌ Model training failed: {e}")
        return False

if __name__ == "__main__":
    print("🏥 MediGuard AI - Real Data Integration Setup")
    print("=" * 50)
    
    # Setup environment
    if setup_environment():
        # Train model
        if train_model():
            print("\n🎉 Setup completed successfully!")
            print("\n🚀 You can now run: python mediguard_real_app.py")
        else:
            print("\n❌ Model training failed!")
    else:
        print("\n❌ Setup failed! Please check your data folder.")