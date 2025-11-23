import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

class RealDataScalingBridge:
    def __init__(self, data_loader):
        self.data_loader = data_loader
        self._learn_feature_ranges()
    
    def _learn_feature_ranges(self):
        """Learn feature ranges from the real dataset"""
        print("📊 Learning feature ranges from real data...")
        
        df = self.data_loader.load_dataset()
        df = self.data_loader.auto_configure_dataset(df)
        X, _ = self.data_loader.prepare_data(df)
        
        self.feature_ranges = {}
        for feature in self.data_loader.feature_names:
            if feature in X.columns:
                min_val = X[feature].min()
                max_val = X[feature].max()
                self.feature_ranges[feature] = (min_val, max_val)
                print(f"   {feature}: [{min_val:.2f}, {max_val:.2f}]")
    
    def scale_features(self, raw_features: Dict) -> Tuple[Dict, List[str]]:
        """Scale raw features using learned ranges"""
        scaled_features = {}
        warnings = []
        
        for feature, value in raw_features.items():
            if feature in self.feature_ranges:
                min_val, max_val = self.feature_ranges[feature]
                
                # Check for outliers
                if value < min_val * 0.5 or value > max_val * 1.5:
                    warnings.append(f"⚠️  {feature} = {value} outside typical range [{min_val:.2f}, {max_val:.2f}]")
                
                # Scale to 0-1
                scaled_value = (value - min_val) / (max_val - min_val)
                scaled_value = np.clip(scaled_value, 0, 1)
                scaled_features[feature] = scaled_value
            else:
                warnings.append(f"❌ Unknown feature: {feature}")
                scaled_features[feature] = value  # Use as-is
        
        return scaled_features, warnings
    
    def get_feature_info(self):
        """Get information about features"""
        feature_info = {}
        for feature, (min_val, max_val) in self.feature_ranges.items():
            feature_info[feature] = {
                'min': min_val,
                'max': max_val,
                'range': max_val - min_val
            }
        return feature_info