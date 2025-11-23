import hashlib
import datetime
import json
import pandas as pd
from typing import Dict, List

class BlockchainLogger:
    def __init__(self):
        self.chain = []
        self.create_genesis_block()
    
    def create_genesis_block(self):
        """Create the first block in the chain"""
        genesis_data = {
            'patient_id': 'GENESIS',
            'prediction': 'SYSTEM_START',
            'confidence': 1.0,
            'timestamp': datetime.datetime.now().isoformat(),
            'previous_hash': '0' * 64,
            'raw_inputs': {}
        }
        
        genesis_hash = self.calculate_hash(genesis_data)
        self.chain.append({
            **genesis_data,
            'hash': genesis_hash,
            'block_index': 0
        })
    
    def calculate_hash(self, data: Dict) -> str:
        """Calculate SHA-256 hash of the data"""
        # Create a deterministic string representation
        data_string = json.dumps(data, sort_keys=True, default=str)
        return hashlib.sha256(data_string.encode()).hexdigest()
    
    def add_prediction(self, patient_id: str, prediction: str, confidence: float, raw_inputs: Dict):
        """Add a new prediction to the blockchain"""
        previous_block = self.chain[-1]
        
        block_data = {
            'patient_id': patient_id,
            'prediction': prediction,
            'confidence': confidence,
            'timestamp': datetime.datetime.now().isoformat(),
            'previous_hash': previous_block['hash'],
            'raw_inputs': raw_inputs
        }
        
        block_hash = self.calculate_hash(block_data)
        block = {
            **block_data,
            'hash': block_hash,
            'block_index': len(self.chain)
        }
        
        self.chain.append(block)
        print(f"✅ Prediction logged to block #{block['block_index']}")
        return block
    
    def verify_chain(self) -> bool:
        """Verify the integrity of the blockchain"""
        for i in range(1, len(self.chain)):
            current_block = self.chain[i]
            previous_block = self.chain[i-1]
            
            # Verify current block's hash
            block_data = {k: v for k, v in current_block.items() if k != 'hash'}
            if current_block['hash'] != self.calculate_hash(block_data):
                print(f"❌ Block {i} hash mismatch!")
                return False
            
            # Verify link to previous block
            if current_block['previous_hash'] != previous_block['hash']:
                print(f"❌ Block {i} previous hash mismatch!")
                return False
        
        print("✅ Blockchain integrity verified")
        return True
    
    def get_chain_dataframe(self) -> pd.DataFrame:
        """Convert blockchain to pandas DataFrame for analysis"""
        if len(self.chain) <= 1:
            return pd.DataFrame()
        
        # Exclude genesis block
        data = []
        for block in self.chain[1:]:
            data.append({
                'Block_Index': block['block_index'],
                'Patient_ID': block['patient_id'],
                'Prediction': block['prediction'],
                'Confidence': f"{block['confidence']:.1%}",
                'Timestamp': block['timestamp'],
                'Hash_Prefix': block['hash'][:16] + '...',
                'Previous_Hash_Prefix': block['previous_hash'][:16] + '...'
            })
        
        return pd.DataFrame(data)
    
    def search_predictions(self, patient_id: str = None, prediction: str = None) -> List[Dict]:
        """Search predictions in the blockchain"""
        results = []
        
        for block in self.chain[1:]:  # Exclude genesis
            match = True
            
            if patient_id and block['patient_id'] != patient_id:
                match = False
            if prediction and block['prediction'] != prediction:
                match = False
            
            if match:
                results.append(block)
        
        return results
    
    def get_statistics(self) -> Dict:
        """Get blockchain statistics"""
        if len(self.chain) <= 1:
            return {}
        
        predictions_df = self.get_chain_dataframe()
        
        stats = {
            'total_predictions': len(predictions_df),
            'unique_patients': predictions_df['Patient_ID'].nunique(),
            'prediction_distribution': predictions_df['Prediction'].value_counts().to_dict(),
            'average_confidence': predictions_df['Confidence'].str.rstrip('%').astype(float).mean(),
            'first_prediction': predictions_df['Timestamp'].min(),
            'last_prediction': predictions_df['Timestamp'].max()
        }
        
        return stats