import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os
from collections import Counter

class SimpleDataLoader:
    def __init__(self, data_folder="data"):
        self.data_folder = data_folder
        self.scaler = StandardScaler()
        self.model = None
        self.feature_names = []
        self.disease_mapping = {}
        
    def load_and_prepare_data(self):
        """Load and prepare data in the simplest way possible"""
        print("📁 Loading dataset...")
        
        # Find CSV file
        csv_files = [f for f in os.listdir(self.data_folder) if f.endswith('.csv')]
        if not csv_files:
            raise FileNotFoundError("No CSV files found in data folder!")
        
        filename = csv_files[0]
        file_path = os.path.join(self.data_folder, filename)
        df = pd.read_csv(file_path)
        
        print(f"✅ Dataset loaded: {filename} - Shape: {df.shape}")
        
        # Use last column as target (simplest approach)
        self.target_column = df.columns[-1]
        self.feature_names = [col for col in df.columns if col != self.target_column]
        
        print(f"🎯 Target: {self.target_column}")
        print(f"🔧 Features: {len(self.feature_names)}")
        
        # Convert all features to numeric in the simplest way
        X = df[self.feature_names].copy()
        for col in X.columns:
            # Convert to category codes if object type, otherwise keep as numeric
            if X[col].dtype == 'object':
                X[col] = pd.Categorical(X[col]).codes
            X[col] = pd.to_numeric(X[col], errors='coerce')
        
        X = X.fillna(0)
        
        # Handle target - remove classes with only 1 sample
        y_original = df[self.target_column]
        
        # Count classes and remove rare ones
        class_counts = Counter(y_original)
        print(f"📊 Original class distribution: {dict(class_counts)}")
        
        # Remove classes with only 1 sample
        valid_classes = [cls for cls, count in class_counts.items() if count > 1]
        valid_mask = y_original.isin(valid_classes)
        
        X_clean = X[valid_mask]
        y_clean = y_original[valid_mask]
        
        print(f"✅ After removing rare classes: {X_clean.shape}")
        
        # Convert target to simple 0,1,2,... encoding
        y_categorical = pd.Categorical(y_clean)
        y_final = y_categorical.codes
        self.disease_mapping = {i: category for i, category in enumerate(y_categorical.categories)}
        
        print(f"🎯 Final classes: {self.disease_mapping}")
        print(f"📊 Final distribution: {dict(Counter(y_final))}")
        
        return X_clean, y_final
    
    def train_model(self):
        """Train a simple model"""
        print("🏥 Training MediGuard AI Model")
        print("=" * 40)
        
        X, y = self.load_and_prepare_data()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"📊 Training set: {X_train.shape}")
        print(f"📊 Test set: {X_test.shape}")
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        print("🔄 Training Random Forest...")
        self.model = RandomForestClassifier(
            n_estimators=50,
            max_depth=10,
            random_state=42,
            n_jobs=1  # Single thread to avoid issues
        )
        
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"🎯 Model trained successfully!")
        print(f"📊 Accuracy: {accuracy:.3f}")
        
        # Show per-class performance
        print(f"\n📈 Classification Report:")
        print(classification_report(y_test, y_pred, 
                                  target_names=[str(cls) for cls in self.disease_mapping.values()]))
        
        return accuracy
    
    def save_model(self):
        """Save the trained model"""
        if self.model is None:
            print("❌ No model to save!")
            return
        
        joblib.dump(self.model, 'trained_model.joblib')
        joblib.dump(self.scaler, 'trained_scaler.joblib')
        joblib.dump({
            'feature_names': self.feature_names,
            'disease_mapping': self.disease_mapping,
            'target_column': self.target_column
        }, 'model_info.joblib')
        
        print("✅ Model saved successfully!")
    
    def predict(self, patient_data):
        """Make a prediction for new patient data"""
        if self.model is None:
            print("❌ Model not trained!")
            return None
        
        # Prepare input data
        input_features = []
        for feature in self.feature_names:
            if feature in patient_data:
                input_features.append(patient_data[feature])
            else:
                input_features.append(0.0)  # Default value for missing features
        
        input_array = np.array(input_features).reshape(1, -1)
        input_scaled = self.scaler.transform(input_array)
        
        # Make prediction
        prediction = self.model.predict(input_scaled)[0]
        probabilities = self.model.predict_proba(input_scaled)[0]
        
        return {
            'disease': self.disease_mapping[prediction],
            'confidence': probabilities[prediction],
            'all_probabilities': {
                self.disease_mapping[i]: prob for i, prob in enumerate(probabilities)
            }
        }

def main():
    """Main function"""
    print("🚀 MediGuard AI - Simple Training")
    print("=" * 40)
    
    try:
        # Initialize and train
        loader = SimpleDataLoader("data")
        accuracy = loader.train_model()
        
        # Save model
        loader.save_model()
        
        # Test with a sample prediction
        print(f"\n🎯 Testing with sample data...")
        
        # Create sample patient data using actual feature names
        sample_patient = {}
        for i, feature in enumerate(loader.feature_names[:10]):  # Use first 10 features
            sample_patient[feature] = i * 10 + 50  # Simple sample values
        
        prediction = loader.predict(sample_patient)
        if prediction:
            print(f"📋 Sample Prediction:")
            print(f"   Disease: {prediction['disease']}")
            print(f"   Confidence: {prediction['confidence']:.3f}")
        
        print(f"\n🎉 MediGuard AI is ready!")
        print(f"📊 Model accuracy: {accuracy:.3f}")
        print(f"🎯 Can predict: {len(loader.disease_mapping)} diseases")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()