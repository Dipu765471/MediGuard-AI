import pandas as pd
import numpy as np
import joblib
import os
from typing import Dict, List
import warnings
warnings.filterwarnings('ignore')

from data_loader import RealDataLoader
from blockchain_logger import BlockchainLogger

class ScalingBridge:
    def __init__(self, data_loader):
        self.data_loader = data_loader
        self.feature_ranges = {}
        
    def learn_ranges_from_data(self, df):
        """Learn feature ranges from the dataset"""
        print("📊 Learning feature ranges from data...")
        
        if self.data_loader.target_column is None:
            self.data_loader.auto_configure_dataset(df)
        
        X, _ = self.data_loader.prepare_data(df)
        
        for feature in self.data_loader.feature_names:
            if feature in X.columns:
                min_val = X[feature].min()
                max_val = X[feature].max()
                self.feature_ranges[feature] = (min_val, max_val)
        
        print(f"✅ Learned ranges for {len(self.feature_ranges)} features")
    
    def scale_features(self, raw_features: Dict) -> tuple:
        """Scale raw features to 0-1 range"""
        scaled_features = {}
        warnings = []
        
        for feature, value in raw_features.items():
            if feature in self.feature_ranges:
                min_val, max_val = self.feature_ranges[feature]
                
                # Check for outliers
                if value < min_val or value > max_val:
                    warnings.append(f"⚠️  {feature} = {value} outside typical range [{min_val:.2f}, {max_val:.2f}]")
                
                # Scale to 0-1
                if max_val > min_val:  # Avoid division by zero
                    scaled_value = (value - min_val) / (max_val - min_val)
                    scaled_value = np.clip(scaled_value, 0, 1)
                else:
                    scaled_value = 0.5  # Middle value if range is zero
                
                scaled_features[feature] = scaled_value
            else:
                warnings.append(f"❌ Unknown feature: {feature}")
                scaled_features[feature] = 0.5  # Default value
        
        return scaled_features, warnings

class MediGuardFixedApp:
    def __init__(self, data_folder="data"):
        self.data_loader = RealDataLoader(data_folder)
        self.scaling_bridge = ScalingBridge(self.data_loader)
        self.blockchain_logger = BlockchainLogger()
        self.model = None
        self.is_trained = False
        
    def initialize(self, use_existing_model=True):
        """Initialize the system"""
        print("🏥 MediGuard AI - Fixed Edition")
        print("=" * 50)
        
        if use_existing_model and self.data_loader.load_model():
            self.model = self.data_loader.model
            self.is_trained = True
            
            # Learn feature ranges for scaling
            df = self.data_loader.load_dataset()
            self.scaling_bridge.learn_ranges_from_data(df)
            
            print("✅ Using pre-trained model")
        else:
            print("🔄 Training new model with real data...")
            self.model, recall = self.data_loader.train_model()
            self.data_loader.save_model()
            self.is_trained = True
            
            # Learn feature ranges
            df = self.data_loader.load_dataset()
            self.scaling_bridge.learn_ranges_from_data(df)
            
            print(f"✅ New model trained with recall: {recall:.3f}")
        
        self._show_system_info()
    
    def _show_system_info(self):
        """Show information about the system"""
        print("\n📊 SYSTEM INFORMATION:")
        print(f"   Features: {len(self.data_loader.feature_names)}")
        print(f"   Diseases: {len(self.data_loader.disease_mapping)}")
        print("   Disease Classes:")
        for class_id, disease_name in self.data_loader.disease_mapping.items():
            print(f"     {class_id}: {disease_name}")
    
    def predict(self, patient_data: Dict) -> Dict:
        """Make prediction for patient data"""
        if not self.is_trained:
            self.initialize()
        
        # Scale features
        scaled_features, warnings = self.scaling_bridge.scale_features(patient_data)
        
        # Prepare feature array
        feature_array = []
        missing_features = []
        
        for feature in self.data_loader.feature_names:
            if feature in scaled_features:
                feature_array.append(scaled_features[feature])
            else:
                feature_array.append(0.0)  # Default for missing features
                missing_features.append(feature)
        
        if missing_features:
            warnings.append(f"⚠️  Missing features: {missing_features}")
        
        feature_array = np.array(feature_array).reshape(1, -1)
        
        # Scale using the trained scaler
        feature_array_scaled = self.data_loader.scaler.transform(feature_array)
        
        # Make prediction
        prediction = self.model.predict(feature_array_scaled)[0]
        probabilities = self.model.predict_proba(feature_array_scaled)[0]
        
        # Prepare result
        disease_name = self.data_loader.disease_mapping.get(prediction, "Unknown")
        confidence = probabilities[prediction]
        
        result = {
            'prediction': disease_name,
            'confidence': float(confidence),
            'all_probabilities': {
                self.data_loader.disease_mapping.get(i, f"Class_{i}"): float(prob) 
                for i, prob in enumerate(probabilities)
            },
            'warnings': warnings,
            'risk_level': 'HIGH' if confidence > 0.7 else 'MODERATE' if confidence > 0.4 else 'LOW',
            'success': True
        }
        
        return result
    
    def demo_prediction(self):
        """Run a demo prediction"""
        print("\n🎯 DEMO PREDICTION")
        print("=" * 30)
        
        # Create realistic sample data based on actual feature names
        sample_patient = {}
        
        # Use actual feature names from your dataset
        feature_names = self.data_loader.feature_names[:10]  # Use first 10 features
        
        for feature in feature_names:
            # Set reasonable default values for demo
            if 'age' in feature.lower():
                sample_patient[feature] = 45
            elif 'bmi' in feature.lower():
                sample_patient[feature] = 25.0
            elif 'glucose' in feature.lower():
                sample_patient[feature] = 100
            elif any(keyword in feature.lower() for keyword in ['chol', 'hdl', 'ldl']):
                sample_patient[feature] = 150
            else:
                sample_patient[feature] = 50.0  # Generic default
        
        print("📋 Sample Patient Data:")
        for feature, value in sample_patient.items():
            print(f"   {feature}: {value}")
        
        # Make prediction
        result = self.predict(sample_patient)
        
        print(f"\n🎯 Prediction: {result['prediction']}")
        print(f"📊 Confidence: {result['confidence']:.1%}")
        print(f"⚠️  Risk Level: {result['risk_level']}")
        
        # Show top probabilities
        print(f"\n📈 Probability Distribution:")
        sorted_probs = sorted(result['all_probabilities'].items(), key=lambda x: x[1], reverse=True)[:3]
        for disease, prob in sorted_probs:
            print(f"   {disease}: {prob:.1%}")
        
        if result['warnings']:
            print(f"\n⚠️  Warnings:")
            for warning in result['warnings']:
                print(f"   {warning}")
        
        # Log to blockchain
        self.blockchain_logger.add_prediction(
            "DEMO_PATIENT", 
            result['prediction'], 
            result['confidence'], 
            sample_patient
        )
        
        return result

def main():
    """Main function"""
    print("🔍 First, let's analyze your dataset...")
    
    # Analyze dataset
    from analyze_dataset import analyze_dataset
    df, target_column, class_distribution = analyze_dataset()
    
    print("\n" + "="*50)
    print("🚀 Starting MediGuard AI with Real Data")
    print("="*50)
    
    # Initialize the app
    app = MediGuardFixedApp("data")
    app.initialize(use_existing_model=False)  # Force retraining
    
    # Run demo
    result = app.demo_prediction()
    
    print(f"\n⛓️  Blockchain entries: {len(app.blockchain_logger.chain) - 1}")
    print("\n🎉 MediGuard AI is Ready!")

if __name__ == "__main__":
    main()