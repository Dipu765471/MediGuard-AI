import hashlib
import json
import time
from datetime import datetime
import threading
from typing import List, Dict, Any
import pickle

class MedicalBlock:
    def __init__(self, index: int, timestamp: float, patient_data: Dict, previous_hash: str):
        self.index = index
        self.timestamp = timestamp
        self.patient_data = patient_data
        self.previous_hash = previous_hash
        self.nonce = 0
        self.hash = self.calculate_hash()
        
    def calculate_hash(self) -> str:
        block_string = json.dumps({
            "index": self.index,
            "timestamp": self.timestamp,
            "patient_data": self.patient_data,
            "previous_hash": self.previous_hash,
            "nonce": self.nonce
        }, sort_keys=True, default=str)
        return hashlib.sha256(block_string.encode()).hexdigest()
    
    def mine_block(self, difficulty: int):
        target = "0" * difficulty
        while self.hash[:difficulty] != target:
            self.nonce += 1
            self.hash = self.calculate_hash()
        print(f"Block mined: {self.hash}")

class MedicalBlockchain:
    def __init__(self):
        self.chain: List[MedicalBlock] = []
        self.difficulty = 2
        self.pending_transactions = []
        self.mining_reward = 100
        self.create_genesis_block()
        
    def create_genesis_block(self):
        genesis_data = {
            "patient_id": "genesis",
            "diagnosis": "System Genesis",
            "confidence": 1.0,
            "risk_factors": [],
            "timestamp": datetime.now().isoformat()
        }
        genesis_block = MedicalBlock(0, time.time(), genesis_data, "0")
        genesis_block.mine_block(self.difficulty)
        self.chain.append(genesis_block)
        
    def get_latest_block(self) -> MedicalBlock:
        return self.chain[-1]
    
    def add_patient_record(self, patient_data: Dict) -> bool:
        """Add patient record to blockchain"""
        try:
            # Validate patient data
            if not self.validate_patient_data(patient_data):
                return False
                
            # Create new block
            new_block = MedicalBlock(
                index=len(self.chain),
                timestamp=time.time(),
                patient_data=patient_data,
                previous_hash=self.get_latest_block().hash
            )
            
            # Mine the block
            new_block.mine_block(self.difficulty)
            
            # Add to chain
            self.chain.append(new_block)
            
            print(f"✅ Patient record added to blockchain: Block #{new_block.index}")
            return True
            
        except Exception as e:
            print(f"❌ Error adding to blockchain: {e}")
            return False
    
    def validate_patient_data(self, patient_data: Dict) -> bool:
        """Validate patient data before adding to blockchain"""
        required_fields = ['patient_id', 'diagnosis', 'confidence', 'risk_factors']
        return all(field in patient_data for field in required_fields)
    
    def is_chain_valid(self) -> bool:
        """Validate the entire blockchain"""
        for i in range(1, len(self.chain)):
            current_block = self.chain[i]
            previous_block = self.chain[i-1]
            
            # Check if current block hash is valid
            if current_block.hash != current_block.calculate_hash():
                return False
                
            # Check if previous hash matches
            if current_block.previous_hash != previous_block.hash:
                return False
                
        return True
    
    def get_patient_history(self, patient_id: str) -> List[Dict]:
        """Get complete medical history for a patient"""
        patient_history = []
        for block in self.chain[1:]:  # Skip genesis block
            if block.patient_data.get('patient_id') == patient_id:
                patient_history.append({
                    'block_index': block.index,
                    'timestamp': datetime.fromtimestamp(block.timestamp),
                    'data': block.patient_data,
                    'block_hash': block.hash
                })
        return patient_history
    
    def get_blockchain_stats(self) -> Dict:
        """Get blockchain statistics"""
        return {
            'total_blocks': len(self.chain),
            'patient_records': len(self.chain) - 1,  # Exclude genesis
            'chain_valid': self.is_chain_valid(),
            'last_block_hash': self.get_latest_block().hash,
            'timestamp': datetime.now().isoformat()
        }

class RealTimeBlockchainManager:
    def __init__(self):
        self.blockchain = MedicalBlockchain()
        self.mining_thread = None
        self.is_mining = False
        
    def add_patient_record_real_time(self, patient_data: Dict) -> str:
        """Add patient record in real-time with immediate feedback"""
        try:
            # Generate unique patient ID if not provided
            if 'patient_id' not in patient_data:
                patient_data['patient_id'] = self.generate_patient_id()
            
            # Add timestamp
            patient_data['timestamp'] = datetime.now().isoformat()
            
            # Start mining in background thread
            self.mining_thread = threading.Thread(
                target=self._mine_and_add_block,
                args=(patient_data,)
            )
            self.mining_thread.daemon = True
            self.mining_thread.start()
            
            return patient_data['patient_id']
            
        except Exception as e:
            print(f"Error in real-time blockchain addition: {e}")
            return None
    
    def _mine_and_add_block(self, patient_data: Dict):
        """Mine and add block in background thread"""
        self.is_mining = True
        success = self.blockchain.add_patient_record(patient_data)
        self.is_mining = False
        return success
    
    def generate_patient_id(self) -> str:
        """Generate unique patient ID"""
        timestamp = str(int(time.time() * 1000))
        random_suffix = hashlib.md5(timestamp.encode()).hexdigest()[:8]
        return f"PAT_{timestamp}_{random_suffix}"
    
    def save_blockchain(self, filename: str = "medical_blockchain.pkl"):
        """Save blockchain to file"""
        try:
            with open(filename, 'wb') as f:
                pickle.dump(self.blockchain, f)
            print(f"✅ Blockchain saved to {filename}")
        except Exception as e:
            print(f"❌ Error saving blockchain: {e}")
    
    def load_blockchain(self, filename: str = "medical_blockchain.pkl"):
        """Load blockchain from file"""
        try:
            with open(filename, 'rb') as f:
                self.blockchain = pickle.load(f)
            print(f"✅ Blockchain loaded from {filename}")
        except FileNotFoundError:
            print("📝 No existing blockchain found, creating new one...")
            self.blockchain = MedicalBlockchain()
        except Exception as e:
            print(f"❌ Error loading blockchain: {e}")
            self.blockchain = MedicalBlockchain()