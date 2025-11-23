#!/usr/bin/env python3
"""
Script to run the MediGuard AI GUI application
"""

import sys
import subprocess
import os

def check_dependencies():
    """Check if required packages are installed"""
    required_packages = ['pandas', 'numpy', 'matplotlib', 'seaborn', 'scikit-learn', 'joblib']
    
    missing_packages = []
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    return missing_packages

def main():
    print("🚀 Starting MediGuard AI GUI Application...")
    print("=" * 50)
    
    # Check dependencies
    missing = check_dependencies()
    if missing:
        print(f"❌ Missing packages: {', '.join(missing)}")
        print("📦 Installing requirements...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements_gui.txt"])
    
    # Check if model exists
    model_files = ['bulletproof_model.joblib', 'trained_model.joblib']
    model_exists = any(os.path.exists(f) for f in model_files)
    
    if not model_exists:
        print("⚠️  No trained model found!")
        print("💡 The application will run but predictions won't work")
        print("💡 Train a model first for full functionality")
    
    # Run the GUI application
    print("🖥️  Starting GUI application...")
    try:
        from mediguard_gui import main as gui_main
        gui_main()
    except Exception as e:
        print(f"❌ Error starting application: {e}")
        input("Press Enter to exit...")

if __name__ == "__main__":
    main()