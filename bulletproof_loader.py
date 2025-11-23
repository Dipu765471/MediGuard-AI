import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib
import os

def bulletproof_training():
    """Absolutely bulletproof training that should work no matter what"""
    print("🔫 Bulletproof MediGuard AI Training")
    print("=" * 40)
    
    try:
        # Step 1: Load data
        data_folder = "data"
        csv_files = [f for f in os.listdir(data_folder) if f.endswith('.csv')]
        
        if not csv_files:
            print("❌ No CSV files found!")
            return False
            
        filename = csv_files[0]
        df = pd.read_csv(os.path.join(data_folder, filename))
        print(f"✅ Loaded: {filename} - {df.shape}")
        
        # Step 2: Simple configuration
        target_col = df.columns[-1]  # Last column is target
        feature_cols = df.columns[:-1].tolist()  # All others are features
        
        print(f"🎯 Target: {target_col}")
        print(f"🔧 Features: {len(feature_cols)}")
        
        # Step 3: Convert everything to numbers
        X = df[feature_cols].copy()
        y = df[target_col].copy()
        
        # Simple conversion: if it's text, make it numbers
        for col in X.columns:
            if X[col].dtype == 'object':
                X[col] = X[col].astype('category').cat.codes
            X[col] = pd.to_numeric(X[col], errors='coerce')
        
        X = X.fillna(0)
        
        # Convert target to simple numbers, remove rare classes
        y_encoded = y.astype('category').cat.codes
        class_counts = y_encoded.value_counts()
        
        # Keep only classes with multiple samples
        valid_classes = class_counts[class_counts > 1].index
        mask = y_encoded.isin(valid_classes)
        
        X_final = X[mask]
        y_final = y_encoded[mask]
        
        # Get disease names
        unique_original = y[mask].unique()
        disease_mapping = {i: str(unique_original[i]) for i in range(len(unique_original))}
        
        print(f"✅ Cleaned data: {X_final.shape}")
        print(f"🎯 Diseases: {disease_mapping}")
        
        # Step 4: Train model (no train/test split for simplicity)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_final)
        
        print("🔄 Training model...")
        model = RandomForestClassifier(
            n_estimators=30,
            max_depth=8,
            random_state=42,
            n_jobs=1
        )
        model.fit(X_scaled, y_final)
        
        # Step 5: Save everything
        joblib.dump(model, 'bulletproof_model.joblib')
        joblib.dump(scaler, 'bulletproof_scaler.joblib')
        joblib.dump({
            'features': feature_cols,
            'diseases': disease_mapping,
            'target': target_col
        }, 'bulletproof_info.joblib')
        
        print("✅ Model saved!")
        
        # Step 6: Quick test
        sample_idx = 0
        sample_pred = model.predict(X_scaled[sample_idx:sample_idx+1])[0]
        actual = y_final.iloc[sample_idx]
        
        print(f"🎯 Quick test:")
        print(f"   Actual: {disease_mapping[actual]}")
        print(f"   Predicted: {disease_mapping[sample_pred]}")
        print(f"   Match: {actual == sample_pred}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

if __name__ == "__main__":
    success = bulletproof_training()
    if success:
        print("\n🎉 SUCCESS! MediGuard AI is trained and ready!")
        print("📁 Model files created:")
        print("   - bulletproof_model.joblib")
        print("   - bulletproof_scaler.joblib") 
        print("   - bulletproof_info.joblib")
    else:
        print("\n💥 Training failed!")