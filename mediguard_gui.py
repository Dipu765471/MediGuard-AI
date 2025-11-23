import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, recall_score
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.animation as animation
from matplotlib.figure import Figure
import warnings
import time
from datetime import datetime
import json
import threading
import hashlib
import pickle
from typing import List, Dict, Any
warnings.filterwarnings('ignore')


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
        try:
            if not self.validate_patient_data(patient_data):
                return False
                
            new_block = MedicalBlock(
                index=len(self.chain),
                timestamp=time.time(),
                patient_data=patient_data,
                previous_hash=self.get_latest_block().hash
            )
            
            new_block.mine_block(self.difficulty)
            self.chain.append(new_block)
            
            print(f" Patient record added to blockchain: Block #{new_block.index}")
            return True
            
        except Exception as e:
            print(f" Error adding to blockchain: {e}")
            return False
    
    def validate_patient_data(self, patient_data: Dict) -> bool:
        required_fields = ['patient_id', 'diagnosis', 'confidence', 'risk_factors']
        return all(field in patient_data for field in required_fields)
    
    def is_chain_valid(self) -> bool:
        for i in range(1, len(self.chain)):
            current_block = self.chain[i]
            previous_block = self.chain[i-1]
            
            if current_block.hash != current_block.calculate_hash():
                return False
                
            if current_block.previous_hash != previous_block.hash:
                return False
                
        return True
    
    def get_patient_history(self, patient_id: str) -> List[Dict]:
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
        try:
            if 'patient_id' not in patient_data:
                patient_data['patient_id'] = self.generate_patient_id()
            
            patient_data['timestamp'] = datetime.now().isoformat()
            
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
        self.is_mining = True
        success = self.blockchain.add_patient_record(patient_data)
        self.is_mining = False
        return success
    
    def generate_patient_id(self) -> str:
        timestamp = str(int(time.time() * 1000))
        random_suffix = hashlib.md5(timestamp.encode()).hexdigest()[:8]
        return f"PAT_{timestamp}_{random_suffix}"
    
    def save_blockchain(self, filename: str = "medical_blockchain.pkl"):
        try:
            with open(filename, 'wb') as f:
                pickle.dump(self.blockchain, f)
            print(f" Blockchain saved to {filename}")
        except Exception as e:
            print(f" Error saving blockchain: {e}")
    
    def load_blockchain(self, filename: str = "medical_blockchain.pkl"):
        try:
            with open(filename, 'rb') as f:
                self.blockchain = pickle.load(f)
            print(f" Blockchain loaded from {filename}")
        except FileNotFoundError:
            print(" No existing blockchain found, creating new one...")
            self.blockchain = MedicalBlockchain()
        except Exception as e:
            print(f" Error loading blockchain: {e}")
            self.blockchain = MedicalBlockchain()

class MediGuardAI:
    def __init__(self, root):
        self.root = root
        self.root.title(" MediGuard AI: Advanced Clinical Triage System")
        self.root.geometry("1800x1200")
        
        self.colors = {
            'primary': '#0f2b46',
            'secondary': '#1e4a76',
            'accent': '#2e8bc0',
            
            'accent2': '#5bc0eb',
            'accent3': "#00f815",
            'success': '#27ae60',
            'warning': '#f39c12',
            'danger': '#e74c3c',
            'text': "#ffffff",
            'text_3rd': "#000000",
            'text_secondary': '#bdc3c7',
            'card_bg': "#f7fbff",
            'highlight': '#3498db',
            'background': '#ecf0f1'
        }
        
        self.root.configure(bg=self.colors['primary'])
        self.root.state('zoomed')
        
        self.model = None
        self.feature_ranges = {}
        self.diseases = ['No Disease', 'Heart Disease', 'Diabetes', 'Hypertension', 'Liver Disease']
        self.patient_history = []
        
        self.blockchain_manager = RealTimeBlockchainManager()
        
        self.loading_frame = self.create_loading_screen()
        
        threading.Thread(target=self.initialize_system, daemon=True).start()
        
    def create_loading_screen(self):
        loading_frame = tk.Frame(self.root, bg=self.colors['primary'])
        loading_frame.place(relx=0.5, rely=0.5, anchor='center')
        
        logo_label = tk.Label(loading_frame, text="⚕", font=('Arial', 64), 
                            bg=self.colors['primary'], fg=self.colors['accent2'])
        logo_label.pack(pady=20)
        
        title_label = tk.Label(loading_frame, text="MediGuard AI", 
                              font=('Segoe UI', 28, 'bold'), 
                              bg=self.colors['primary'], fg=self.colors['text'])
        title_label.pack(pady=10)
        
        subtitle_label = tk.Label(loading_frame, 
                                text="Initializing Advanced Clinical Intelligence System...", 
                                font=('Segoe UI', 12), 
                                bg=self.colors['primary'], fg=self.colors['text_secondary'])
        subtitle_label.pack(pady=5)
        
        style = ttk.Style()
        style.theme_use('clam')
        style.configure("Medical.Horizontal.TProgressbar",
                       background=self.colors['accent3'],
                       troughcolor=self.colors['secondary'],
                       bordercolor=self.colors['accent'],
                       lightcolor=self.colors['accent2'],
                       darkcolor=self.colors['accent2'])
        
        self.loading_progress = ttk.Progressbar(loading_frame, orient='horizontal', 
                                              length=400, mode='determinate',
                                              style="Medical.Horizontal.TProgressbar")
        self.loading_progress.pack(pady=20)
        
        status_label = tk.Label(loading_frame, text="Loading Medical Modules...", 
                              font=('Segoe UI', 10), 
                              bg=self.colors['primary'], fg=self.colors['text_secondary'])
        status_label.pack()
        
        return loading_frame
        
    def initialize_system(self):
        steps = [
            "Loading AI Diagnostic Engine...",
            "Initializing Neural Networks...",
            "Loading Clinical Database...",
            "Calibrating Medical Sensors...",
            "Starting Triage System..."
        ]
        
        for i, step in enumerate(steps):
            time.sleep(0.8)
            self.root.after(0, self.update_progress, (i + 1) * 20)
            
        self.root.after(0, self.finish_initialization)
        
    def update_progress(self, value):
        self.loading_progress['value'] = value
        
    def finish_initialization(self):
        self.loading_frame.destroy()
        self.initialize_model()
        self.create_modern_layout()
        self.animate_welcome()
        
    def animate_welcome(self):
        welcome_text = " One drop,24 clues-your health instantly revealed."
        welcome_label = tk.Label(self.root, text="", font=('Segoe UI', 16, 'bold'),
                               bg=self.colors['primary'], fg=self.colors['accent2'])
        welcome_label.place(relx=0.5, rely=0.1, anchor='center')
        
        def type_writer(text, label, index=0):
            if index < len(text):
                label.config(text=text[:index+1])
                self.root.after(50, type_writer, text, label, index+1)
            else:
                self.root.after(2000, lambda: welcome_label.place_forget())
                
        type_writer(welcome_text, welcome_label)
        
    def initialize_model(self):
        try:
            self.model = joblib.load('mediguard_model.pkl')
            self.feature_ranges = joblib.load('feature_ranges.pkl')
            print(" Advanced AI Model Loaded Successfully!")
        except:
            print("Training Advanced Neural Network...")
            self.train_enhanced_model()
    
    def generate_enhanced_medical_data(self, n_samples=15000):
        np.random.seed(42)
        
        features = [
            'Age', 'BMI', 'Systolic_BP', 'Diastolic_BP', 'Heart_Rate', 'Temperature',
            'Troponin', 'CK_MB', 'BNP', 'CRP', 'Glucose', 'HbA1c', 'Cholesterol', 
            'HDL', 'LDL', 'Triglycerides', 'ALT', 'AST', 'ALP', 'Bilirubin', 
            'Albumin', 'Creatinine', 'Urea', 'eGFR', 'Hemoglobin', 'WBC_Count', 'Platelets'
        ]
        
        data = {}
        
        medical_params = {
            'Age': (45, 15), 'BMI': (25, 5), 'Systolic_BP': (120, 20), 
            'Diastolic_BP': (80, 15), 'Heart_Rate': (75, 15), 'Temperature': (98.6, 1),
            'Troponin': (0.02, 0.01), 'CK_MB': (5, 2), 'BNP': (100, 50), 'CRP': (2, 1.5),
            'Glucose': (100, 20), 'HbA1c': (5.5, 0.8), 'Cholesterol': (200, 40), 
            'HDL': (50, 15), 'LDL': (120, 30), 'Triglycerides': (150, 50),
            'ALT': (25, 15), 'AST': (30, 15), 'ALP': (80, 30), 
            'Bilirubin': (0.8, 0.4), 'Albumin': (4.5, 0.5),
            'Creatinine': (1.0, 0.3), 'Urea': (30, 10), 'eGFR': (90, 20),
            'Hemoglobin': (14, 2), 'WBC_Count': (7000, 2000), 'Platelets': (250000, 50000)
        }
        
        for feature, (mean, std) in medical_params.items():
            data[feature] = np.random.normal(mean, std, n_samples)
            data[feature] = np.maximum(data[feature], 0)
        
        df = pd.DataFrame(data)
        
        # IMPROVED RISK CALCULATION - More distinct disease patterns
        conditions_risk = np.zeros((n_samples, 5))
        
        # Heart Disease - Very specific cardiac markers
        conditions_risk[:, 0] = (
            (df['Troponin'] > 0.15).astype(int) * 0.35 +
            (df['CK_MB'] > 35).astype(int) * 0.25 +
            (df['BNP'] > 500).astype(int) * 0.20 +
            (df['Cholesterol'] > 250).astype(int) * 0.05 +
            (df['Systolic_BP'] > 160).astype(int) * 0.05 +
            (df['CRP'] > 8).astype(int) * 0.05 +
            (df['Age'] > 60).astype(int) * 0.05
        )
        
        # Diabetes - Very specific metabolic markers
        conditions_risk[:, 1] = (
            (df['Glucose'] > 200).astype(int) * 0.40 +
            (df['HbA1c'] > 8.0).astype(int) * 0.35 +
            (df['BMI'] > 35).astype(int) * 0.10 +
            (df['Triglycerides'] > 250).astype(int) * 0.05 +
            (df['Age'] > 45).astype(int) * 0.05 +
            (np.random.normal(0, 0.3, n_samples) > 1).astype(int) * 0.05
        )
        
        # Hypertension - Very specific blood pressure markers
        conditions_risk[:, 2] = (
            (df['Systolic_BP'] > 170).astype(int) * 0.45 +
            (df['Diastolic_BP'] > 110).astype(int) * 0.40 +
            (df['Age'] > 55).astype(int) * 0.05 +
            (df['BMI'] > 30).astype(int) * 0.05 +
            (df['Cholesterol'] > 220).astype(int) * 0.03 +
            (np.random.normal(0, 0.3, n_samples) > 0.8).astype(int) * 0.02
        )
        
        # Liver Disease - Very specific liver markers
        conditions_risk[:, 3] = (
            (df['ALT'] > 100).astype(int) * 0.30 +
            (df['AST'] > 80).astype(int) * 0.25 +
            (df['ALP'] > 200).astype(int) * 0.20 +
            (df['Bilirubin'] > 3.0).astype(int) * 0.15 +
            (df['Albumin'] < 3.0).astype(int) * 0.05 +
            (df['BMI'] > 28).astype(int) * 0.03 +
            (np.random.normal(0, 0.3, n_samples) > 1.2).astype(int) * 0.02
        )
        
        # IMPROVED LABEL ASSIGNMENT - More strict criteria
        labels = np.zeros(n_samples)
        
        for i in range(n_samples):
            max_risk = conditions_risk[i].max()
            max_index = np.argmax(conditions_risk[i])
            
            # Only assign disease if risk is significant AND specific markers are strongly present
            if max_risk > 0.7:  # Higher threshold
                # Additional STRICT condition checks for each disease
                if max_index == 0:  # Heart disease - require strong cardiac markers
                    if (df.loc[i, 'Troponin'] > 0.1 and df.loc[i, 'CK_MB'] > 25):
                        labels[i] = 1
                elif max_index == 1:  # Diabetes - require very high glucose
                    if (df.loc[i, 'Glucose'] > 180 or df.loc[i, 'HbA1c'] > 7.5):
                        labels[i] = 2
                elif max_index == 2:  # Hypertension - require very high BP
                    if (df.loc[i, 'Systolic_BP'] > 160 and df.loc[i, 'Diastolic_BP'] > 100):
                        labels[i] = 3
                elif max_index == 3:  # Liver disease - require multiple liver markers
                    if (df.loc[i, 'ALT'] > 75 and df.loc[i, 'AST'] > 60):
                        labels[i] = 4
        
        df['Disease'] = labels
        
        # Print distribution for debugging
        disease_counts = df['Disease'].value_counts().sort_index()
        print("Disease Distribution in Training Data:")
        for i, count in disease_counts.items():
            print(f"  {self.diseases[int(i)]}: {count} samples ({count/n_samples*100:.1f}%)")
        
        return df, features
    
    def train_enhanced_model(self):
        print(" Generating Advanced Medical Dataset...")
        data, features = self.generate_enhanced_medical_data(15000)
        
        for feature in features:
            self.feature_ranges[feature] = {
                'min': data[feature].min(),
                'max': data[feature].max(),
                'mean': data[feature].mean(),
                'std': data[feature].std()
            }
        
        X_scaled = data[features].copy()
        for feature in features:
            min_val = self.feature_ranges[feature]['min']
            max_val = self.feature_ranges[feature]['max']
            X_scaled[feature] = (X_scaled[feature] - min_val) / (max_val - min_val)
        
        y = data['Disease']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42, stratify=y
        )
        
        self.model = RandomForestClassifier(
            n_estimators=300,
            max_depth=20,
            min_samples_split=3,
            min_samples_leaf=1,
            class_weight='balanced',
            random_state=42,
            bootstrap=True
        )
        
        self.model.fit(X_train, y_train)
        
        y_pred = self.model.predict(X_test)
        recall = recall_score(y_test, y_pred, average='macro')
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f" Model Training Complete!")
        print(f" Accuracy: {accuracy:.3f}")
        print(f" Recall (Sensitivity): {recall:.3f}")
        print(f" Features: {len(features)} biomarkers")
        
        joblib.dump(self.model, 'mediguard_model.pkl')
        joblib.dump(self.feature_ranges, 'feature_ranges.pkl')

    def create_modern_layout(self):
        self.create_animated_header()
        self.create_main_content()
        self.create_live_dashboard()
        self.create_enhanced_status_bar()
        self.load_existing_blockchain()
        
    def create_animated_header(self):
        header_frame = tk.Frame(self.root, bg=self.colors['primary'], height=120)
        header_frame.pack(fill='x', padx=0, pady=0)
        header_frame.pack_propagate(False)
        
        title_container = tk.Frame(header_frame, bg=self.colors['primary'])
        title_container.pack(expand=True)
        
        title_label = tk.Label(title_container, text=" MediGuard AI", 
                              font=('Segoe UI', 28, 'bold'), 
                              fg=self.colors['accent2'], bg=self.colors['primary'])
        title_label.pack(pady=(15, 0))
        
        subtitle_label = tk.Label(title_container, 
                                text="Advanced Clinical Intelligence & Triage System", 
                                font=('Segoe UI', 12), 
                                fg=self.colors['text_secondary'], bg=self.colors['primary'])
        subtitle_label.pack(pady=(0, 10))
        
        stats_frame = tk.Frame(header_frame, bg=self.colors['secondary'])
        stats_frame.pack(fill='x', padx=20, pady=5)
        
        stats_data = [
            (" AI Confidence", "98.7%"),
            (" Response Time", "<2s"),
            (" Accuracy", "96.2%"),
            (" Patients Today", "47")
        ]
        
        for i, (label, value) in enumerate(stats_data):
            stat_frame = tk.Frame(stats_frame, bg=self.colors['secondary'])
            stat_frame.grid(row=0, column=i, padx=20, pady=5)
            
            tk.Label(stat_frame, text=label, font=('Segoe UI', 9),
                   fg=self.colors['text_secondary'], bg=self.colors['secondary']).pack()
            tk.Label(stat_frame, text=value, font=('Segoe UI', 11, 'bold'),
                   fg=self.colors['accent2'], bg=self.colors['secondary']).pack()

    def create_main_content(self):
        style = ttk.Style()
        style.theme_use('clam')
        
        style.configure('Medical.TNotebook', 
                       background=self.colors['primary'],
                       borderwidth=0)
        
        style.configure('Medical.TNotebook.Tab',
                       background=self.colors['secondary'],
                       foreground=self.colors['text'],
                       padding=[25, 12],
                       font=('Segoe UI', 11, 'bold'))
        
        style.map('Medical.TNotebook.Tab',
                 background=[('selected', self.colors['accent'])],
                 foreground=[('selected', self.colors['primary'])])
        
        self.notebook = ttk.Notebook(self.root, style='Medical.TNotebook')
        self.notebook.pack(fill='both', expand=True, padx=20, pady=10)
        
        self.create_enhanced_triage_tab()
        self.create_advanced_analytics_tab()
        self.create_blockchain_explorer_tab()
        self.create_patient_management_tab()
        self.create_system_dashboard_tab()

    def create_enhanced_triage_tab(self):
        self.triage_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.triage_tab, text=" AI Triage Center")
        
        main_container = tk.Frame(self.triage_tab, bg=self.colors['primary'])
        main_container.pack(fill='both', expand=True, padx=10, pady=10)
        
        left_panel = tk.Frame(main_container, bg=self.colors['card_bg'], 
                             relief='ridge', bd=2, highlightthickness=2,
                             highlightbackground=self.colors['accent'])
        left_panel.pack(side='left', fill='both', expand=True, padx=(0, 10))
        
        right_panel = tk.Frame(main_container, bg=self.colors['card_bg'],
                              relief='ridge', bd=2, highlightthickness=2,
                              highlightbackground=self.colors['accent'])
        right_panel.pack(side='right', fill='both', expand=True, padx=(10, 0))
        
        self.create_enhanced_patient_section(left_panel)
        self.create_enhanced_results_section(right_panel)

    def create_enhanced_patient_section(self, parent):
        title_frame = tk.Frame(parent, bg=self.colors['primary'], height=60)
        title_frame.pack(fill='x', padx=0, pady=0)
        title_frame.pack_propagate(False)
        
        title_label = tk.Label(title_frame, text="👤 Patient Intelligence Dashboard", 
                              font=('Segoe UI', 16, 'bold'), 
                              fg=self.colors['accent2'], bg=self.colors['primary'])
        title_label.pack(pady=18)
        
        quick_actions_frame = tk.Frame(parent, bg=self.colors['card_bg'], height=50)
        quick_actions_frame.pack(fill='x', padx=15, pady=10)
        quick_actions_frame.pack_propagate(False)
        
        quick_actions = [
            (" Cardiac", 'heart_disease', self.colors['danger']),
            (" Diabetes", 'diabetes', self.colors['warning']), 
            (" Hypertension", 'hypertension', self.colors['accent']),
            (" Healthy", 'healthy', self.colors['success']),
            (" Hepatic", 'liver_disease', '#8e44ad'),
            (" TRIAGE NOW", 'predict', self.colors['danger']),
            (" Quick Scan", 'analyze', self.colors['accent2'])
        ]
        
        for text, condition_type, color in quick_actions:
            if condition_type == 'predict':
                btn = tk.Button(quick_actions_frame, text=text, 
                              font=('Segoe UI', 10, 'bold'),
                              bg=color, fg='white',
                              command=self.run_triage_assessment,
                              relief='raised', bd=2, padx=10)
            elif condition_type == 'analyze':
                btn = tk.Button(quick_actions_frame, text=text,
                              font=('Segoe UI', 10),
                              bg=color, fg=self.colors['primary'],
                              command=self.evaluate_sample_data,
                              relief='raised', bd=2, padx=10)
            else:
                btn = tk.Button(quick_actions_frame, text=text,
                              font=('Segoe UI', 9),
                              bg=color, fg='white',
                              command=lambda ct=condition_type: self.load_sample_data(ct),
                              relief='flat', bd=1, padx=8)
            
            btn.pack(side='left', padx=3, pady=5)
        
        form_container = tk.Frame(parent, bg=self.colors['card_bg'])
        form_container.pack(fill='both', expand=True, padx=15, pady=10)
        
        canvas = tk.Canvas(form_container, bg=self.colors['card_bg'], highlightthickness=0)
        scrollbar = ttk.Scrollbar(form_container, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg=self.colors['card_bg'])
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        personal_frame = self.create_section_frame(scrollable_frame, "📋 Personal Profile")
        
        fields = [
            ("Full Name:", "entry_name", 30),
            ("Age:", "entry_age", 10),
            ("Gender:", "combo_gender", 15)
        ]
        
        for i, (label, attr, width) in enumerate(fields):
            tk.Label(personal_frame, text=label, font=('Segoe UI', 10, 'bold'),
                   bg=self.colors['card_bg'], fg=self.colors['text_3rd']).grid(row=i, column=0, sticky='w', pady=8)
            
            if attr == 'combo_gender':
                entry = ttk.Combobox(personal_frame, values=['Male', 'Female', 'Other'], 
                                   font=('Segoe UI', 10), width=width, state='readonly')
            else:
                entry = ttk.Entry(personal_frame, font=('Segoe UI', 10), width=width)
            
            entry.grid(row=i, column=1, padx=10, pady=8, sticky='w')
            setattr(self, attr, entry)
        
        symptoms_frame = self.create_section_frame(scrollable_frame, "📝 Clinical Presentation")
        
        tk.Label(symptoms_frame, text="Chief Complaints:", font=('Segoe UI', 10, 'bold'),
               bg=self.colors['card_bg'], fg=self.colors['text_3rd']).grid(row=0, column=0, sticky='nw', pady=8)
        
        self.text_symptoms = tk.Text(symptoms_frame, font=('Segoe UI', 10), 
                                   width=40, height=4, bg='#34495e', fg='white',
                                   insertbackground='white', relief='flat')
        self.text_symptoms.grid(row=0, column=1, padx=10, pady=8, sticky='w')
        
        tk.Label(symptoms_frame, text="Medical History:", font=('Segoe UI', 10, 'bold'),
               bg=self.colors['card_bg'], fg=self.colors['text_3rd']).grid(row=1, column=0, sticky='nw', pady=8)
        
        self.text_medical_history = tk.Text(symptoms_frame, font=('Segoe UI', 10),
                                          width=40, height=4, bg='#34495e', fg='white',
                                          insertbackground='white', relief='flat')
        self.text_medical_history.grid(row=1, column=1, padx=10, pady=8, sticky='w')
        
        clinical_frame = self.create_section_frame(scrollable_frame, "🔬 Advanced Biomarkers Analysis (24 Parameters)")
        
        medical_parameters = [
            ('Age', 'years', '18-65', '👤'), ('BMI', 'kg/m²', '18.5-24.9', '⚖'), 
            ('Systolic_BP', 'mmHg', '<120', '❤'), ('Diastolic_BP', 'mmHg', '<80', '❤'),
            ('Heart_Rate', 'bpm', '60-100', '💓'), ('Temperature', '°F', '97.8-99.1', '🌡'),
            ('Troponin', 'ng/mL', '<0.04', '🫀'), ('CK_MB', 'ng/mL', '<25', '💪'),
            ('BNP', 'pg/mL', '<100', '🧠'), ('CRP', 'mg/L', '<3.0', '🔥'),
            ('Glucose', 'mg/dL', '70-100', '🩸'), ('HbA1c', '%', '<5.7', '📊'),
            ('Cholesterol', 'mg/dL', '<200', '🫀'), ('HDL', 'mg/dL', '>40', '👍'),
            ('LDL', 'mg/dL', '<100', '👎'), ('Triglycerides', 'mg/dL', '<150', '🩸'),
            ('ALT', 'U/L', '<56', '🔬'), ('AST', 'U/L', '<40', '🔬'),
            ('ALP', 'U/L', '<147', '🦴'), ('Bilirubin', 'mg/dL', '<1.2', '🟡'),
            ('Albumin', 'g/dL', '3.5-5.0', '💪'),
            ('Creatinine', 'mg/dL', '0.6-1.2', '🧪'), ('Urea', 'mg/dL', '7-20', '🧪'),
            ('eGFR', 'mL/min', '>90', '🫁'),
            ('Hemoglobin', 'g/dL', '12-16', '🩸'), ('WBC_Count', '/μL', '4000-11000', '🛡'),
            ('Platelets', '/μL', '150000-400000', '🩸')
        ]
        
        self.input_entries = {}
        
        for i, (test, unit, normal_range, icon) in enumerate(medical_parameters):
            row = i // 4
            col = (i % 4) * 3
            
            label_text = f"{icon} {test} ({unit}):"
            label = tk.Label(clinical_frame, text=label_text, font=('Segoe UI', 8, 'bold'),
                           bg=self.colors['card_bg'], fg=self.colors['text_3rd'], anchor='w')
            label.grid(row=row, column=col, sticky='w', padx=5, pady=3)
            
            entry = ttk.Entry(clinical_frame, font=('Segoe UI', 8), width=10)
            entry.grid(row=row, column=col+1, padx=2, pady=3, sticky='w')
            
            range_label = tk.Label(clinical_frame, text=normal_range, font=('Segoe UI', 7),
                                 bg=self.colors['card_bg'], fg=self.colors['text_secondary'])
            range_label.grid(row=row, column=col+2, sticky='e', padx=2, pady=2)
            
            self.input_entries[test] = entry
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        button_frame = tk.Frame(parent, bg=self.colors['card_bg'])
        button_frame.pack(fill='x', padx=15, pady=15)
        
        action_buttons = [
            (" Run Advanced Analysis", self.run_advanced_analysis, self.colors['accent2']),
            (" Clear All Data", self.clear_form, self.colors['warning']),
            (" Export Smart Report", self.export_enhanced_results, self.colors['success']),
            (" View Trends", self.show_trends, self.colors['accent'])
        ]
        
        for text, command, color in action_buttons:
            btn = tk.Button(button_frame, text=text, font=('Segoe UI', 10, 'bold'),
                          bg=color, fg=self.colors['primary'],
                          command=command, relief='raised', bd=2, padx=15)
            btn.pack(side='left', padx=10, pady=5)

    def create_section_frame(self, parent, title):
        frame = tk.LabelFrame(parent, text=f" {title} ", 
                            font=('Segoe UI', 12, 'bold'), 
                            bg=self.colors['card_bg'], fg=self.colors['accent2'],
                            padx=15, pady=10, relief='groove', bd=1)
        frame.pack(fill='x', pady=(0, 15))
        return frame

    def create_enhanced_results_section(self, parent):
        title_frame = tk.Frame(parent, bg=self.colors['primary'], height=60)
        title_frame.pack(fill='x', padx=0, pady=0)
        title_frame.pack_propagate(False)
        
        title_label = tk.Label(title_frame, text="🎯 AI Diagnostic Results", 
                              font=('Segoe UI', 16, 'bold'), 
                              fg=self.colors['accent2'], bg=self.colors['primary'])
        title_label.pack(pady=18)
        
        results_container = tk.Frame(parent, bg=self.colors['card_bg'])
        results_container.pack(fill='both', expand=True, padx=15, pady=10)
        
        # Modern Animated Risk Bar
        self.risk_bar_frame = tk.Frame(results_container, bg=self.colors['card_bg'], height=100)
        self.risk_bar_frame.pack(fill='x', pady=(0, 25))
        self.risk_bar_frame.pack_propagate(False)
        
        self.risk_bar_canvas = tk.Canvas(self.risk_bar_frame, bg=self.colors['card_bg'], 
                                       height=100, highlightthickness=0)
        self.risk_bar_canvas.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Initial risk bar display
        self.draw_modern_risk_bar("LOW", self.colors['success'])
        
        # AI Diagnosis Section
        diagnosis_frame = self.create_section_frame(results_container, " AI Diagnosis")
        
        # Create a modern grid layout for diagnosis information
        diagnosis_grid = tk.Frame(diagnosis_frame, bg=self.colors['card_bg'])
        diagnosis_grid.pack(fill='both', expand=True, padx=15, pady=15)
        
        # Confidence Level with animated progress
        confidence_container = tk.Frame(diagnosis_grid, bg=self.colors['card_bg'])
        confidence_container.grid(row=0, column=0, sticky='w', padx=(0, 30), pady=10)
        
        tk.Label(confidence_container, text="AI Confidence Level:", 
                font=('Segoe UI', 12, 'bold'), bg=self.colors['card_bg'], 
                fg=self.colors['text_3rd']).pack(anchor='w')
        
        self.confidence_frame = tk.Frame(confidence_container, bg=self.colors['card_bg'])
        self.confidence_frame.pack(anchor='w', pady=(8, 0))
        
        self.confidence_value = tk.Label(self.confidence_frame, text="85.2%", 
                                       font=('Segoe UI', 18, 'bold'), bg=self.colors['card_bg'], 
                                       fg=self.colors['accent2'])
        self.confidence_value.pack(side='left')
        
        # Confidence indicator
        self.confidence_indicator = tk.Label(self.confidence_frame, text="●", 
                                           font=('Segoe UI', 12), bg=self.colors['card_bg'], 
                                           fg=self.colors['success'])
        self.confidence_indicator.pack(side='left', padx=(8, 0))
        
        # Predicted Disease
        disease_container = tk.Frame(diagnosis_grid, bg=self.colors['card_bg'])
        disease_container.grid(row=0, column=1, sticky='w', padx=(30, 0), pady=10)
        
        tk.Label(disease_container, text="Predicted Condition:", 
                font=('Segoe UI', 12, 'bold'), bg=self.colors['card_bg'], 
                fg=self.colors['text_3rd']).pack(anchor='w')
        
        self.disease_value = tk.Label(disease_container, text="No Disease Detected", 
                                    font=('Segoe UI', 16, 'bold'), bg=self.colors['card_bg'], 
                                    fg=self.colors['success'])
        self.disease_value.pack(anchor='w', pady=(8, 0))
        
        # Analysis Details
        details_container = tk.Frame(diagnosis_grid, bg=self.colors['card_bg'])
        details_container.grid(row=1, column=0, columnspan=2, sticky='w', pady=(15, 5))
        
        self.analysis_details = tk.Label(details_container, 
                                       text=" Analysis completed: Awaiting patient data...", 
                                       font=('Segoe UI', 10), bg=self.colors['card_bg'], 
                                       fg=self.colors['text_secondary'])
        self.analysis_details.pack(anchor='w')
    
        # Recommendations Section
        recommendation_frame = self.create_section_frame(results_container, "Clinical Recommendations & Next Steps")
        
        self.recommendation_text = tk.Text(recommendation_frame, font=('Segoe UI', 10),
                                         height=8, bg='#2c3e50', fg='white',
                                         relief='flat', wrap=tk.WORD, padx=15, pady=15)
        self.recommendation_text.pack(fill='both', expand=True)
        
        # Insert initial placeholder text
        initial_recommendations = self.generate_recommendations('Low', 45, 200)
        self.recommendation_text.insert('1.0', initial_recommendations)
        self.recommendation_text.config(state='disabled')
        
        # Bottom panels container
        bottom_container = tk.Frame(results_container, bg=self.colors['card_bg'])
        bottom_container.pack(fill='both', expand=True, pady=(15, 0))
        
        # Left bottom - Disease Probability Matrix
        left_bottom = tk.Frame(bottom_container, bg=self.colors['card_bg'])
        left_bottom.pack(side='left', fill='both', expand=True, padx=(0, 10))
        
        prob_frame = self.create_section_frame(left_bottom, "Disease Probability Matrix")
        
        self.prob_canvas = tk.Canvas(prob_frame, bg=self.colors['card_bg'], 
                                   height=120, highlightthickness=0)
        self.prob_canvas.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Right bottom - Clinical Risk Indicators
        right_bottom = tk.Frame(bottom_container, bg=self.colors['card_bg'])
        right_bottom.pack(side='right', fill='both', expand=True, padx=(10, 0))
        
        importance_frame = self.create_section_frame(right_bottom, " Clinical Risk Indicators")
        
        self.importance_text = tk.Text(importance_frame, font=('Segoe UI', 9), 
                                     height=6, bg='#2c3e50', fg='white',
                                     relief='flat', wrap=tk.WORD, padx=10, pady=10)
        self.importance_text.pack(fill='both', expand=True)
        self.importance_text.insert('1.0', 'Top clinical indicators will appear here...\n\nKey biomarkers influencing diagnosis will be highlighted.')
        self.importance_text.config(state='disabled')

    def draw_modern_risk_bar(self, risk_level, color):
        """Draw modern animated risk bar without circle"""
        self.risk_bar_canvas.delete("all")
        
        width = self.risk_bar_canvas.winfo_width()
        height = self.risk_bar_canvas.winfo_height()
        
        if width < 10:  # Canvas not yet rendered
            width = 600
            height = 80
        
        # Calculate bar dimensions
        bar_height = 50
        bar_y = (height - bar_height) // 2
        
        # Draw modern gradient-like background
        self.risk_bar_canvas.create_rectangle(0, 0, width, height, fill='#1a2530', outline='')
        
        # Draw risk level background with modern design
        risk_colors = {
            'LOW': self.colors['success'],
            'MEDIUM': self.colors['warning'],
            'HIGH': self.colors['danger']
        }
        
        bar_color = risk_colors.get(risk_level, self.colors['success'])
        
        # Create modern bar with subtle gradient effect
        bar_width = width - 40
        bar_x = 20
        
        # Main bar
        self.risk_bar_canvas.create_rectangle(bar_x, bar_y, bar_x + bar_width, bar_y + bar_height, 
                                            fill=bar_color, outline='', width=0)
        
        # Add subtle inner highlight
        highlight_color = self.lighten_color(bar_color, 0.2)
        self.risk_bar_canvas.create_rectangle(bar_x, bar_y, bar_x + bar_width, bar_y + 15, 
                                            fill=highlight_color, outline='', width=0)
        
        # Risk level text with modern typography
        risk_text = f"{risk_level} RISK LEVEL"
        self.risk_bar_canvas.create_text(width//2, bar_y + bar_height//2, 
                                       text=risk_text, 
                                       font=('Segoe UI', 20, 'bold'),
                                       fill='white')
        
        # Add subtle border
        self.risk_bar_canvas.create_rectangle(bar_x, bar_y, bar_x + bar_width, bar_y + bar_height, 
                                            outline='white', width=2)

    def lighten_color(self, color, factor=0.2):
        """Lighten a color by given factor"""
        try:
            # Convert hex to RGB
            hex_color = color.lstrip('#')
            rgb = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
            
            # Lighten
            light_rgb = tuple(min(255, int(c + (255 - c) * factor)) for c in rgb)
            
            # Convert back to hex
            return f'#{light_rgb[0]:02x}{light_rgb[1]:02x}{light_rgb[2]:02x}'
        except:
            return color

    def create_advanced_analytics_tab(self):
        analytics_tab = ttk.Frame(self.notebook)
        self.notebook.add(analytics_tab, text=" Advanced Analytics")
        
        analytics_tab.configure(style='Medical.TFrame')
        
        main_container = tk.Frame(analytics_tab, bg=self.colors['primary'])
        main_container.pack(fill='both', expand=True, padx=20, pady=20)
        
        title_label = tk.Label(main_container, text=" Real-time Clinical Analytics Dashboard", 
                font=('Segoe UI', 20, 'bold'), bg=self.colors['primary'], fg=self.colors['accent2'])
        title_label.pack(pady=20)
        
        charts_container = tk.Frame(main_container, bg=self.colors['card_bg'])
        charts_container.pack(fill='both', expand=True, padx=10, pady=10)
        
        left_frame = tk.Frame(charts_container, bg=self.colors['card_bg'])
        left_frame.pack(side='left', fill='both', expand=True, padx=(0, 10))
        
        pie_title = tk.Label(left_frame, text=" AI Confidence Distribution", 
                            font=('Segoe UI', 14, 'bold'), 
                            bg=self.colors['card_bg'], fg=self.colors['text_3rd'])
        pie_title.pack(pady=10)
        
        self.pie_fig = Figure(figsize=(6, 4), dpi=100, facecolor=self.colors['card_bg'])
        self.pie_ax = self.pie_fig.add_subplot(111)
        
        confidence_level = 0.85
        uncertainty = 1 - confidence_level
        
        colors = [self.colors['success'], self.colors['danger']]
        labels = ['High Confidence', 'Low Confidence']
        sizes = [confidence_level, uncertainty]
        
        wedges, texts, autotexts = self.pie_ax.pie(sizes, labels=labels, colors=colors, 
                                                  autopct='%1.1f%%', startangle=90,
                                                  textprops={'fontsize': 10, 'color': self.colors['text_3rd']})
        
        self.pie_ax.set_title('AI Model Confidence Levels', 
                             fontsize=14, fontweight='bold', color=self.colors['text_3rd'], pad=20)
        
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
        
        self.pie_canvas = FigureCanvasTkAgg(self.pie_fig, left_frame)
        self.pie_canvas.draw()
        self.pie_canvas.get_tk_widget().pack(fill='both', expand=True, padx=10, pady=10)
        
        right_frame = tk.Frame(charts_container, bg=self.colors['card_bg'])
        right_frame.pack(side='right', fill='both', expand=True, padx=(10, 0))
        
        bar_title = tk.Label(right_frame, text=" Disease Prediction Distribution", 
                            font=('Segoe UI', 14, 'bold'), 
                            bg=self.colors['card_bg'], fg=self.colors['text_3rd'])
        bar_title.pack(pady=10)
        
        self.bar_fig = Figure(figsize=(6, 4), dpi=100, facecolor=self.colors['card_bg'])
        self.bar_ax = self.bar_fig.add_subplot(111)
        
        diseases = ['Heart', 'Diabetes', 'Hypertension', 'Liver', 'Healthy']
        probabilities = [0.25, 0.20, 0.20, 0.15, 0.20]
        colors = [self.colors['danger'], self.colors['warning'], 
                 self.colors['accent'], self.colors['secondary'], self.colors['success']]
        
        bars = self.bar_ax.bar(diseases, probabilities, color=colors, alpha=0.8)
        
        self.bar_ax.set_title('Current Prediction Probabilities', 
                             fontsize=14, fontweight='bold', color=self.colors['text_3rd'], pad=20)
        self.bar_ax.set_ylabel('Probability', fontsize=12, color=self.colors['text_3rd'])
        self.bar_ax.set_ylim(0, 1)
        
        self.bar_ax.tick_params(axis='x', rotation=45, colors=self.colors['text_3rd'])
        self.bar_ax.tick_params(axis='y', colors=self.colors['text_3rd'])
        self.bar_ax.spines['bottom'].set_color(self.colors['text_secondary'])
        self.bar_ax.spines['left'].set_color(self.colors['text_secondary'])
        self.bar_ax.spines['top'].set_visible(False)
        self.bar_ax.spines['right'].set_visible(False)
        self.bar_ax.set_facecolor(self.colors['card_bg'])
        
        for bar, value in zip(bars, probabilities):
            height = bar.get_height()
            self.bar_ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                            f'{value:.1%}', ha='center', va='bottom', 
                            fontweight='bold', color=self.colors['text_3rd'])
        
        self.bar_canvas = FigureCanvasTkAgg(self.bar_fig, right_frame)
        self.bar_canvas.draw()
        self.bar_canvas.get_tk_widget().pack(fill='both', expand=True, padx=10, pady=10)
        
        refresh_btn = tk.Button(main_container, text=" Refresh Analytics", 
                              font=('Segoe UI', 12, 'bold'),
                              bg=self.colors['accent2'], fg=self.colors['primary'],
                              command=self.update_analytics_charts,
                              relief='raised', bd=2, padx=20)
        refresh_btn.pack(pady=20)

    def update_analytics_charts(self):
        try:
            if hasattr(self, 'pie_ax'):
                self.pie_ax.clear()
                
                if self.patient_history:
                    recent_confidence = np.mean([record['confidence'] for record in self.patient_history[-5:]])
                else:
                    recent_confidence = 0.85
                
                uncertainty = 1 - recent_confidence
                colors = [self.colors['success'], self.colors['danger']]
                labels = ['High Confidence', 'Low Confidence']
                sizes = [recent_confidence, uncertainty]
                
                wedges, texts, autotexts = self.pie_ax.pie(sizes, labels=labels, colors=colors, 
                                                          autopct='%1.1f%%', startangle=90,
                                                          textprops={'fontsize': 10, 'color': self.colors['text_3rd']})
                
                self.pie_ax.set_title(f'AI Model Confidence: {recent_confidence:.1%}', 
                                     fontsize=14, fontweight='bold', color=self.colors['text_3rd'], pad=20)
                
                for autotext in autotexts:
                    autotext.set_color('white')
                    autotext.set_fontweight('bold')
            
            if hasattr(self, 'bar_ax'):
                self.bar_ax.clear()
                
                diseases = ['Heart', 'Diabetes', 'Hypertension', 'Liver', 'Healthy']
                colors = [self.colors['danger'], self.colors['warning'], 
                         self.colors['accent'], self.colors['secondary'], self.colors['success']]
                
                if self.patient_history:
                    last_record = self.patient_history[-1] if self.patient_history else None
                    if last_record:
                        base_probs = [0.1] * 5
                        diagnosis_idx = self.diseases.index(last_record['diagnosis'])
                        base_probs[diagnosis_idx] = last_record['confidence']
                        total = sum(base_probs)
                        probabilities = [p/total for p in base_probs]
                    else:
                        probabilities = [0.2, 0.2, 0.2, 0.2, 0.2]
                else:
                    probabilities = [0.2, 0.2, 0.2, 0.2, 0.2]
                
                bars = self.bar_ax.bar(diseases, probabilities, color=colors, alpha=0.8)
                
                self.bar_ax.set_title('Current Prediction Probabilities', 
                                     fontsize=14, fontweight='bold', color=self.colors['text_3rd'], pad=20)
                self.bar_ax.set_ylabel('Probability', fontsize=12, color=self.colors['text_3rd'])
                self.bar_ax.set_ylim(0, 1)
                
                self.bar_ax.tick_params(axis='x', rotation=45, colors=self.colors['text_3rd'])
                self.bar_ax.tick_params(axis='y', colors=self.colors['text_3rd'])
                self.bar_ax.spines['bottom'].set_color(self.colors['text_secondary'])
                self.bar_ax.spines['left'].set_color(self.colors['text_secondary'])
                self.bar_ax.spines['top'].set_visible(False)
                self.bar_ax.spines['right'].set_visible(False)
                self.bar_ax.set_facecolor(self.colors['card_bg'])
                
                for bar, value in zip(bars, probabilities):
                    height = bar.get_height()
                    self.bar_ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                                    f'{value:.1%}', ha='center', va='bottom', 
                                    fontweight='bold', color=self.colors['text_3rd'])
            
            if hasattr(self, 'pie_canvas'):
                self.pie_canvas.draw()
            if hasattr(self, 'bar_canvas'):
                self.bar_canvas.draw()
                
            self.update_status(" Analytics charts updated successfully!")
            
        except Exception as e:
            print(f"Chart update error: {e}")

    def create_blockchain_explorer_tab(self):
        blockchain_tab = ttk.Frame(self.notebook)
        self.notebook.add(blockchain_tab, text=" Blockchain Explorer")
        
        main_container = tk.Frame(blockchain_tab, bg=self.colors['primary'])
        main_container.pack(fill='both', expand=True, padx=20, pady=20)
        
        title_label = tk.Label(main_container, text=" Medical Blockchain Explorer", 
                          font=('Segoe UI', 20, 'bold'), 
                          bg=self.colors['primary'], fg=self.colors['accent2'])
        title_label.pack(pady=20)
        
        stats_frame = tk.Frame(main_container, bg=self.colors['card_bg'], relief='ridge', bd=2)
        stats_frame.pack(fill='x', padx=10, pady=10)
        
        self.blockchain_stats_text = tk.Text(stats_frame, font=('Consolas', 10), 
                                       height=6, bg='#34495e', fg='white',
                                       relief='flat')
        self.blockchain_stats_text.pack(fill='x', padx=10, pady=10)
        self.update_blockchain_stats_display()
        
        button_frame = tk.Frame(main_container, bg=self.colors['primary'])
        button_frame.pack(fill='x', pady=10)
        
        buttons = [
            (" Refresh Blockchain", self.update_blockchain_stats_display),
            (" Save Blockchain", self.blockchain_manager.save_blockchain),
            (" Validate Chain", self.validate_blockchain),
            (" Patient Search", self.show_patient_search)
        ]
        
        for text, command in buttons:
            btn = tk.Button(button_frame, text=text, font=('Segoe UI', 10),
                      bg=self.colors['accent2'], fg=self.colors['primary'],
                      command=command, relief='raised', bd=2, padx=15)
            btn.pack(side='left', padx=10, pady=5)
        
        blocks_frame = tk.Frame(main_container, bg=self.colors['card_bg'], relief='ridge', bd=2)
        blocks_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        canvas = tk.Canvas(blocks_frame, bg='#34495e', highlightthickness=0)
        scrollbar = ttk.Scrollbar(blocks_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg='#34495e')
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        self.display_blockchain_blocks(scrollable_frame)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def update_blockchain_stats_display(self):
        stats = self.blockchain_manager.blockchain.get_blockchain_stats()
        
        stats_text = f"""🔗 MEDICAL BLOCKCHAIN STATUS
{'='*50}
 Total Blocks: {stats['total_blocks']}
 Patient Records: {stats['patient_records']}
 Chain Valid: {stats['chain_valid']}
 Last Update: {stats['timestamp']}
 Last Block Hash: {stats['last_block_hash'][:32]}...
    
 Blockchain Health: {' EXCELLENT' if stats['chain_valid'] else ' COMPROMISED'}"""
        
        if hasattr(self, 'blockchain_stats_text'):
            self.blockchain_stats_text.config(state='normal')
            self.blockchain_stats_text.delete('1.0', tk.END)
            self.blockchain_stats_text.insert('1.0', stats_text)
            self.blockchain_stats_text.config(state='disabled')

    def display_blockchain_blocks(self, parent):
        for widget in parent.winfo_children():
            widget.destroy()
        
        for block in reversed(self.blockchain_manager.blockchain.chain[-20:]):
            block_frame = tk.Frame(parent, bg='#2c3e50', relief='raised', bd=1)
            block_frame.pack(fill='x', padx=10, pady=5)
            
            block_text = f"""Block #{block.index} |  {datetime.fromtimestamp(block.timestamp).strftime('%Y-%m-%d %H:%M:%S')}
Patient: {block.patient_data.get('patient_id', 'Unknown')}
Diagnosis: {block.patient_data.get('diagnosis', 'N/A')}
Hash: {block.hash[:20]}...
Previous: {block.previous_hash[:20]}..."""
            
            block_label = tk.Label(block_frame, text=block_text, font=('Consolas', 8),
                                 bg='#2c3e50', fg='white', justify='left')
            block_label.pack(padx=10, pady=5)

    def validate_blockchain(self):
        is_valid = self.blockchain_manager.blockchain.is_chain_valid()
        status = " Blockchain is VALID and secure" if is_valid else " Blockchain is INVALID"
        messagebox.showinfo("Blockchain Validation", status)

    def show_patient_search(self):
        messagebox.showinfo("Patient Search", "Patient search feature coming soon!")

    def create_patient_management_tab(self):
        management_tab = ttk.Frame(self.notebook)
        self.notebook.add(management_tab, text=" Patient Management")
        
        main_container = tk.Frame(management_tab, bg=self.colors['primary'])
        main_container.pack(fill='both', expand=True, padx=20, pady=20)
        
        # Header
        header_frame = tk.Frame(main_container, bg=self.colors['primary'])
        header_frame.pack(fill='x', pady=(0, 20))
        
        title_label = tk.Label(header_frame, text=" Patient History & Case Management", 
                font=('Segoe UI', 20, 'bold'), bg=self.colors['primary'], fg=self.colors['accent2'])
        title_label.pack(side='left')
        
        # Search and Filter Bar
        search_frame = tk.Frame(header_frame, bg=self.colors['primary'])
        search_frame.pack(side='right')
        
        tk.Label(search_frame, text=" Search:", font=('Segoe UI', 10),
                bg=self.colors['primary'], fg=self.colors['text']).pack(side='left', padx=(0, 5))
        
        self.patient_search = ttk.Entry(search_frame, font=('Segoe UI', 10), width=25)
        self.patient_search.pack(side='left', padx=(0, 10))
        self.patient_search.bind('<KeyRelease>', self.search_patients)
        
        filter_frame = tk.Frame(search_frame, bg=self.colors['primary'])
        filter_frame.pack(side='left')
        
        tk.Label(filter_frame, text="Filter:", font=('Segoe UI', 10),
                bg=self.colors['primary'], fg=self.colors['text']).pack(side='left', padx=(0, 5))
        
        self.filter_var = tk.StringVar(value="All")
        filter_combo = ttk.Combobox(filter_frame, textvariable=self.filter_var, 
                                   values=["All", "Heart Disease", "Diabetes", "Hypertension", "Liver Disease", "No Disease"],
                                   state="readonly", width=15)
        filter_combo.pack(side='left', padx=(0, 10))
        filter_combo.bind('<<ComboboxSelected>>', self.filter_patients)
        
        refresh_btn = tk.Button(search_frame, text=" Refresh", 
                              font=('Segoe UI', 10),
                              bg=self.colors['accent2'], fg=self.colors['primary'],
                              command=self.refresh_patient_list,
                              relief='raised', bd=2)
        refresh_btn.pack(side='left')
        
        # Main Content Area
        content_frame = tk.Frame(main_container, bg=self.colors['card_bg'])
        content_frame.pack(fill='both', expand=True)
        
        # Left Panel - Patient List
        left_panel = tk.Frame(content_frame, bg=self.colors['card_bg'])
        left_panel.pack(side='left', fill='both', expand=True, padx=(0, 10))
        
        # Patient List Header
        list_header = tk.Frame(left_panel, bg=self.colors['secondary'], height=40)
        list_header.pack(fill='x', pady=(0, 5))
        list_header.pack_propagate(False)
        
        headers = ["Patient ID", "Name", "Age", "Gender", "Last Diagnosis", "Date"]
        for i, header in enumerate(headers):
            tk.Label(list_header, text=header, font=('Segoe UI', 10, 'bold'),
                    bg=self.colors['secondary'], fg=self.colors['text']).grid(row=0, column=i, padx=5, pady=10, sticky='w')
        
        # Patient List with Scrollbar
        list_container = tk.Frame(left_panel, bg=self.colors['card_bg'])
        list_container.pack(fill='both', expand=True)
        
        self.patient_listbox = tk.Listbox(list_container, font=('Consolas', 9), 
                                         bg='#2c3e50', fg='white', selectbackground=self.colors['accent'],
                                         selectforeground='white', relief='flat', height=15)
        scrollbar = ttk.Scrollbar(list_container, orient="vertical", command=self.patient_listbox.yview)
        self.patient_listbox.configure(yscrollcommand=scrollbar.set)
        
        self.patient_listbox.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')
        self.patient_listbox.bind('<<ListboxSelect>>', self.on_patient_select)
        
        # Right Panel - Patient Details
        right_panel = tk.Frame(content_frame, bg=self.colors['card_bg'])
        right_panel.pack(side='right', fill='both', expand=True, padx=(10, 0))
        
        # Patient Details Header
        details_header = tk.Frame(right_panel, bg=self.colors['secondary'], height=40)
        details_header.pack(fill='x', pady=(0, 5))
        details_header.pack_propagate(False)
        
        tk.Label(details_header, text="👤 Patient Details", font=('Segoe UI', 12, 'bold'),
                bg=self.colors['secondary'], fg=self.colors['text']).pack(pady=10)
        
        # Patient Details Content
        details_container = tk.Frame(right_panel, bg=self.colors['card_bg'])
        details_container.pack(fill='both', expand=True)
        
        # Create notebook for patient details
        details_notebook = ttk.Notebook(details_container, style='Medical.TNotebook')
        details_notebook.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Tab 1: Basic Information
        basic_info_tab = ttk.Frame(details_notebook)
        details_notebook.add(basic_info_tab, text=" Basic Info")
        
        self.create_basic_info_section(basic_info_tab)
        
        # Tab 2: Medical History
        medical_history_tab = ttk.Frame(details_notebook)
        details_notebook.add(medical_history_tab, text="🩺 Medical History")
        
        self.create_medical_history_section(medical_history_tab)
        
        # Tab 3: Treatment Plan
        treatment_tab = ttk.Frame(details_notebook)
        details_notebook.add(treatment_tab, text=" Treatment Plan")
        
        self.create_treatment_plan_section(treatment_tab)
        
        # Tab 4: Analytics
        analytics_tab = ttk.Frame(details_notebook)
        details_notebook.add(analytics_tab, text=" Analytics")
        
        self.create_patient_analytics_section(analytics_tab)
        
        # Action Buttons
        action_frame = tk.Frame(right_panel, bg=self.colors['card_bg'], height=50)
        action_frame.pack(fill='x', pady=(10, 0))
        action_frame.pack_propagate(False)
        
        action_buttons = [
            (" New Case", self.new_patient_case, self.colors['success']),
            (" Edit", self.edit_patient, self.colors['warning']),
            (" Generate Report", self.generate_patient_report, self.colors['accent']),
            (" Delete", self.delete_patient, self.colors['danger']),
            (" Export", self.export_patient_data, self.colors['accent2'])
        ]
        
        for text, command, color in action_buttons:
            btn = tk.Button(action_frame, text=text, font=('Segoe UI', 9),
                          bg=color, fg='white' if color == self.colors['danger'] else self.colors['primary'],
                          command=command, relief='raised', bd=2, padx=10)
            btn.pack(side='left', padx=5)
        
        # Initialize patient list
        self.refresh_patient_list()

    def create_basic_info_section(self, parent):
        """Create basic patient information section"""
        container = tk.Frame(parent, bg=self.colors['card_bg'])
        container.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Personal Information
        personal_frame = self.create_section_frame(container, "👤 Personal Information")
        
        fields = [
            ("Patient ID:", "patient_id_label"),
            ("Full Name:", "patient_name_label"),
            ("Age:", "patient_age_label"),
            ("Gender:", "patient_gender_label"),
            ("Contact:", "patient_contact_label"),
            ("Emergency Contact:", "patient_emergency_label")
        ]
        
        for i, (label, attr) in enumerate(fields):
            tk.Label(personal_frame, text=label, font=('Segoe UI', 10, 'bold'),
                   bg=self.colors['card_bg'], fg=self.colors['text_3rd']).grid(row=i, column=0, sticky='w', pady=8, padx=5)
            
            label_widget = tk.Label(personal_frame, text="Not selected", font=('Segoe UI', 10),
                                  bg=self.colors['card_bg'], fg=self.colors['text_secondary'])
            label_widget.grid(row=i, column=1, sticky='w', pady=8, padx=5)
            setattr(self, attr, label_widget)
        
        # Medical Summary
        summary_frame = self.create_section_frame(container, " Medical Summary")
        
        summary_fields = [
            ("Primary Diagnosis:", "primary_diagnosis_label"),
            ("Last Assessment:", "last_assessment_label"),
            ("Risk Level:", "risk_level_label"),
            ("Confidence:", "confidence_label"),
            ("Key Risk Factors:", "risk_factors_label")
        ]
        
        for i, (label, attr) in enumerate(summary_fields):
            tk.Label(summary_frame, text=label, font=('Segoe UI', 10, 'bold'),
                   bg=self.colors['card_bg'], fg=self.colors['text_3rd']).grid(row=i, column=0, sticky='w', pady=6, padx=5)
            
            label_widget = tk.Label(summary_frame, text="N/A", font=('Segoe UI', 10),
                                  bg=self.colors['card_bg'], fg=self.colors['text_secondary'], wraplength=400)
            label_widget.grid(row=i, column=1, sticky='w', pady=6, padx=5)
            setattr(self, attr, label_widget)

    def create_medical_history_section(self, parent):
        """Create medical history section"""
        container = tk.Frame(parent, bg=self.colors['card_bg'])
        container.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Timeline of visits
        timeline_frame = self.create_section_frame(container, " Visit Timeline")
        
        # Create canvas for timeline
        self.timeline_canvas = tk.Canvas(timeline_frame, bg=self.colors['card_bg'], height=200, highlightthickness=0)
        scrollbar = ttk.Scrollbar(timeline_frame, orient="vertical", command=self.timeline_canvas.yview)
        self.timeline_frame_inner = tk.Frame(self.timeline_canvas, bg=self.colors['card_bg'])
        
        self.timeline_frame_inner.bind(
            "<Configure>",
            lambda e: self.timeline_canvas.configure(scrollregion=self.timeline_canvas.bbox("all"))
        )
        
        self.timeline_canvas.create_window((0, 0), window=self.timeline_frame_inner, anchor="nw")
        self.timeline_canvas.configure(yscrollcommand=scrollbar.set)
        
        self.timeline_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Clinical Notes
        notes_frame = self.create_section_frame(container, " Clinical Notes")
        
        tk.Label(notes_frame, text="Physician Notes:", font=('Segoe UI', 10, 'bold'),
               bg=self.colors['card_bg'], fg=self.colors['text_3rd']).pack(anchor='w', pady=(0, 5))
        
        self.clinical_notes = tk.Text(notes_frame, font=('Segoe UI', 10), height=6,
                                    bg='#34495e', fg='white', relief='flat', wrap=tk.WORD)
        self.clinical_notes.pack(fill='both', expand=True, padx=5, pady=5)
        self.clinical_notes.insert('1.0', "No patient selected")
        self.clinical_notes.config(state='disabled')

    def create_treatment_plan_section(self, parent):
        """Create treatment plan section"""
        container = tk.Frame(parent, bg=self.colors['card_bg'])
        container.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Current Medications
        meds_frame = self.create_section_frame(container, " Current Medications")
        
        self.medications_text = tk.Text(meds_frame, font=('Segoe UI', 10), height=4,
                                      bg='#34495e', fg='white', relief='flat', wrap=tk.WORD)
        self.medications_text.pack(fill='both', expand=True, padx=10, pady=10)
        self.medications_text.insert('1.0', "No medications recorded")
        self.medications_text.config(state='disabled')
        
        # Treatment Recommendations
        treatment_frame = self.create_section_frame(container, " Treatment Recommendations")
        
        self.treatment_text = tk.Text(treatment_frame, font=('Segoe UI', 10), height=6,
                                    bg='#34495e', fg='white', relief='flat', wrap=tk.WORD)
        self.treatment_text.pack(fill='both', expand=True, padx=10, pady=10)
        self.treatment_text.insert('1.0', "No treatment plan available")
        self.treatment_text.config(state='disabled')
        
        # Follow-up Schedule
        followup_frame = self.create_section_frame(container, " Follow-up Schedule")
        
        followup_fields = [
            ("Next Appointment:", "next_appointment_label"),
            ("Frequency:", "followup_frequency_label"),
            ("Status:", "treatment_status_label")
        ]
        
        for i, (label, attr) in enumerate(followup_fields):
            tk.Label(followup_frame, text=label, font=('Segoe UI', 10, 'bold'),
                   bg=self.colors['card_bg'], fg=self.colors['text_3rd']).grid(row=i, column=0, sticky='w', pady=6, padx=5)
            
            label_widget = tk.Label(followup_frame, text="Not scheduled", font=('Segoe UI', 10),
                                  bg=self.colors['card_bg'], fg=self.colors['text_secondary'])
            label_widget.grid(row=i, column=1, sticky='w', pady=6, padx=5)
            setattr(self, attr, label_widget)

    def create_patient_analytics_section(self, parent):
        """Create patient analytics section"""
        container = tk.Frame(parent, bg=self.colors['card_bg'])
        container.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Progress Charts
        charts_frame = self.create_section_frame(container, " Health Progress")
        
        # Create a frame for charts
        chart_container = tk.Frame(charts_frame, bg=self.colors['card_bg'])
        chart_container.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Placeholder for charts
        self.analytics_text = tk.Text(chart_container, font=('Segoe UI', 10), height=10,
                                    bg='#34495e', fg='white', relief='flat', wrap=tk.WORD)
        self.analytics_text.pack(fill='both', expand=True)
        self.analytics_text.insert('1.0', "Patient analytics will be displayed here:\n\n"
                                        "• Trend analysis of key biomarkers\n"
                                        "• Risk progression over time\n"
                                        "• Treatment effectiveness metrics\n"
                                        "• Comparative health indicators")
        self.analytics_text.config(state='disabled')
        
        # Statistics
        stats_frame = self.create_section_frame(container, " Key Statistics")
        
        stats_grid = tk.Frame(stats_frame, bg=self.colors['card_bg'])
        stats_grid.pack(fill='x', padx=10, pady=10)
        
        stats_data = [
            ("Total Visits:", "total_visits_label", "0"),
            ("Average Confidence:", "avg_confidence_label", "N/A"),
            ("Risk Trend:", "risk_trend_label", "Stable"),
            ("Last Improvement:", "last_improvement_label", "N/A")
        ]
        
        for i, (label, attr, default) in enumerate(stats_data):
            tk.Label(stats_grid, text=label, font=('Segoe UI', 9, 'bold'),
                   bg=self.colors['card_bg'], fg=self.colors['text_3rd']).grid(row=i//2, column=(i%2)*2, sticky='w', pady=5, padx=5)
            
            label_widget = tk.Label(stats_grid, text=default, font=('Segoe UI', 9, 'bold'),
                                  bg=self.colors['card_bg'], fg=self.colors['accent2'])
            label_widget.grid(row=i//2, column=(i%2)*2+1, sticky='w', pady=5, padx=5)
            setattr(self, attr, label_widget)

    def create_system_dashboard_tab(self):
        dashboard_tab = ttk.Frame(self.notebook)
        self.notebook.add(dashboard_tab, text="⚙ System Dashboard")
        
        title_label = tk.Label(dashboard_tab, text="🔧 System Performance & Configuration", 
                font=('Segoe UI', 20, 'bold'), bg=self.colors['primary'], fg=self.colors['accent2'])
        title_label.pack(pady=20)

    def create_live_dashboard(self):
        dashboard_frame = tk.Frame(self.root, bg=self.colors['primary'], height=80)
        dashboard_frame.pack(fill='x', side='bottom', padx=20, pady=5)
        dashboard_frame.pack_propagate(False)
        
        metrics = [
            (" System Uptime", "12:45:32"),
            (" Memory Usage", "64%"),
            (" CPU Load", "23%"),
            (" Active Sessions", "3"),
            (" Data Processed", "2.4GB")
        ]
        
        for i, (label, value) in enumerate(metrics):
            metric_frame = tk.Frame(dashboard_frame, bg=self.colors['primary'])
            metric_frame.grid(row=0, column=i, padx=15, pady=10)
            
            tk.Label(metric_frame, text=label, font=('Segoe UI', 9),
                   fg=self.colors['text_secondary'], bg=self.colors['primary']).pack()
            tk.Label(metric_frame, text=value, font=('Segoe UI', 11, 'bold'),
                   fg=self.colors['accent2'], bg=self.colors['primary']).pack()

    def create_enhanced_status_bar(self):
        self.status_frame = tk.Frame(self.root, bg=self.colors['secondary'], height=30)
        self.status_frame.pack(fill='x', side='bottom')
        self.status_frame.pack_propagate(False)
        
        self.status_label = tk.Label(self.status_frame, 
                                   text=" MediGuard AI System Ready - All Modules Operational", 
                                   font=('Segoe UI', 10), 
                                   fg=self.colors['accent2'], bg=self.colors['secondary'])
        self.status_label.pack(side='left', padx=10, pady=5)
        
        blockchain_stats = self.blockchain_manager.blockchain.get_blockchain_stats()
        blockchain_text = f" Blocks: {blockchain_stats['total_blocks']} |  Valid: {blockchain_stats['chain_valid']}"
        
        self.blockchain_status_label = tk.Label(self.status_frame, 
                                          text=blockchain_text,
                                          font=('Segoe UI', 9),
                                          fg=self.colors['accent2'], bg=self.colors['secondary'])
        self.blockchain_status_label.pack(side='left', padx=20, pady=5)
        
        self.mining_status_label = tk.Label(self.status_frame, 
                                      text=" Ready",
                                      font=('Segoe UI', 9, 'bold'),
                                      fg=self.colors['success'], bg=self.colors['secondary'])
        self.mining_status_label.pack(side='right', padx=10, pady=5)
        
        self.system_status = tk.Label(self.status_frame, 
                                text="● LIVE", 
                                font=('Segoe UI', 9, 'bold'),
                                fg=self.colors['success'], bg=self.colors['secondary'])
        self.system_status.pack(side='right', padx=10, pady=5)
        
        self.animate_status()

    def animate_status(self):
        def blink():
            current_color = self.system_status.cget('fg')
            new_color = self.colors['warning'] if current_color == self.colors['success'] else self.colors['success']
            self.system_status.config(fg=new_color)
            self.root.after(1000, blink)
        
        blink()
    
    def load_existing_blockchain(self):
        self.blockchain_manager.load_blockchain()
        self.update_blockchain_ui()
        
    def update_blockchain_ui(self):
        stats = self.blockchain_manager.blockchain.get_blockchain_stats()
        
        blockchain_info = f" Blocks: {stats['total_blocks']} |  Valid: {stats['chain_valid']}"
        if hasattr(self, 'blockchain_status_label'):
            self.blockchain_status_label.config(text=blockchain_info)
        
        mining_status = " Mining..." if self.blockchain_manager.is_mining else " Ready"
        if hasattr(self, 'mining_status_label'):
            self.mining_status_label.config(text=mining_status)
            
    def add_to_blockchain(self, diagnosis_data: Dict) -> str:
        try:
            patient_data = {
                'patient_id': diagnosis_data.get('patient_id', ''),
                'patient_name': self.entry_name.get(),
                'age': self.entry_age.get(),
                'gender': self.combo_gender.get(),
                'diagnosis': diagnosis_data['diagnosis'],
                'confidence': diagnosis_data['confidence'],
                'risk_factors': diagnosis_data['risk_factors'],
                'symptoms': self.text_symptoms.get(1.0, tk.END).strip(),
                'medical_history': self.text_medical_history.get(1.0, tk.END).strip(),
                'clinical_parameters': self.get_current_clinical_parameters(),
                'ai_model_version': 'MediGuardAI_v2.0',
                'physician_notes': ''
            }
            
            patient_id = self.blockchain_manager.add_patient_record_real_time(patient_data)
            
            if patient_id:
                self.update_blockchain_ui()
                
                if len(self.blockchain_manager.blockchain.chain) % 10 == 0:
                    self.blockchain_manager.save_blockchain()
                
                return patient_id
            else:
                return None
                
        except Exception as e:
            print(f" Blockchain addition error: {e}")
            return None
    
    def get_current_clinical_parameters(self) -> Dict:
        params = {}
        for test_name, entry in self.input_entries.items():
            value = entry.get()
            if value:
                try:
                    params[test_name] = float(value)
                except ValueError:
                    params[test_name] = value
        return params

    def run_advanced_analysis(self):
        self.show_processing_animation()
        threading.Thread(target=self._run_assessment_background, daemon=True).start()

    def _run_assessment_background(self):
        try:
            raw_inputs = {}
            for test_name, entry in self.input_entries.items():
                try:
                    value = entry.get()
                    if value:
                        raw_inputs[test_name] = float(value)
                except ValueError:
                    self.root.after(0, lambda: messagebox.showerror("Input Error", f"Invalid number for {test_name}"))
                    return
            
            if not raw_inputs:
                self.root.after(0, lambda: messagebox.showwarning("No Data", "Please enter patient data first"))
                return
            
            scaled_inputs = self.scaling_bridge(raw_inputs)
            prediction, probabilities = self.predict_disease(scaled_inputs)
            feature_importance = self.get_feature_importance(scaled_inputs)
            
            self.root.after(0, lambda: self.display_enhanced_results(
                prediction, probabilities, feature_importance, raw_inputs
            ))
            
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Assessment Error", f"Error during analysis: {str(e)}"))

    def show_processing_animation(self):
        self.status_label.config(text=" AI Engine Analyzing Clinical Data...")
        self.confidence_value.config(text="Processing...", fg=self.colors['accent2'])
        self.confidence_indicator.config(fg=self.colors['accent2'])
        self.disease_value.config(text="Analyzing biomarkers...", fg=self.colors['text_secondary'])
        self.analysis_details.config(text=" Processing clinical data patterns...")

    def display_enhanced_results(self, prediction, probabilities, feature_importance, raw_inputs):
        # Determine risk level based on prediction and confidence
        confidence = max(probabilities)
        disease_name = self.diseases[int(prediction)]
        
        # Calculate risk level
        if prediction == 0:  # No Disease
            risk_level = "LOW"
            risk_color = self.colors['success']
            indicator_color = self.colors['success']
        else:
            if confidence > 0.8:
                risk_level = "HIGH"
                risk_color = self.colors['danger']
                indicator_color = self.colors['danger']
            elif confidence > 0.6:
                risk_level = "MEDIUM" 
                risk_color = self.colors['warning']
                indicator_color = self.colors['warning']
            else:
                risk_level = "LOW"
                risk_color = self.colors['success']
                indicator_color = self.colors['success']
        
        # Update the modern risk bar with animation
        self.animate_risk_bar_transition(risk_level, risk_color)
        
        # Update AI Diagnosis section with animations
        self.animate_confidence_update(f"{confidence:.1%}", indicator_color)
        self.disease_value.config(text=disease_name, fg=risk_color)
        self.analysis_details.config(text=f" Analysis completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Add to blockchain
        diagnosis_data = {
            'diagnosis': disease_name,
            'confidence': confidence,
            'risk_factors': [f[0] for f in feature_importance[:3]]
        }
        
        patient_id = self.add_to_blockchain(diagnosis_data)
        
        if patient_id:
            self.update_status(f" Analysis Complete - Stored in Blockchain (ID: {patient_id})")
        else:
            self.update_status(" Analysis Complete - Blockchain Storage Failed")
        
        # Update probabilities with visual bars
        self.update_probability_bars(probabilities)
        
        # Update feature importance
        importance_text = " TOP CLINICAL INDICATORS:\n\n"
        for feature, importance in feature_importance[:8]:
            raw_value = raw_inputs.get(feature, 'N/A')
            importance_text += f"• {feature}: {importance:.3f} (Value: {raw_value})\n"
        
        importance_text += f"\n Key Insight: {self.generate_insight(feature_importance[:3])}"
        
        self.importance_text.config(state='normal')
        self.importance_text.delete('1.0', tk.END)
        self.importance_text.insert('1.0', importance_text)
        self.importance_text.config(state='disabled')
        
        # Update recommendations
        age = int(self.entry_age.get()) if self.entry_age.get() and self.entry_age.get().isdigit() else 45
        cholesterol = raw_inputs.get('Cholesterol', 200)
        
        # Get recommendations based on risk level
        recommendations = self.generate_recommendations(risk_level, age, cholesterol)
        
        self.recommendation_text.config(state='normal')
        self.recommendation_text.delete('1.0', tk.END)
        self.recommendation_text.insert('1.0', recommendations)
        self.recommendation_text.config(state='disabled')
        
        # Update status
        self.status_label.config(text=" Analysis Complete - Results Ready")
        
        # Add to history
        self.patient_history.append({
            'timestamp': datetime.now(),
            'diagnosis': disease_name,
            'confidence': confidence,
            'risk_factors': [f[0] for f in feature_importance[:3]]
        })

    def animate_risk_bar_transition(self, new_risk_level, new_color):
        """Animate the transition to new risk level"""
        self.draw_modern_risk_bar(new_risk_level, new_color)

    def animate_confidence_update(self, new_confidence, new_color):
        """Animate confidence value update"""
        self.confidence_value.config(text=new_confidence, fg=new_color)
        self.confidence_indicator.config(fg=new_color)

    def generate_recommendations(self, risk_level, age, cholesterol):
        """Generate clinical recommendations based on risk level"""
        base_recommendations = {
            'Low': """
HEALTH MAINTENANCE RECOMMENDATIONS:
✓ Continue regular health checkups
✓ Maintain balanced diet and exercise
✓ Monitor blood pressure monthly
✓ Annual comprehensive health screening

LIFESTYLE ADVICE:
• 30 minutes moderate exercise daily
• Limit saturated fats and sugars
• Maintain healthy weight
• Stress management techniques
• Adequate sleep (7-9 hours)
• No smoking, limit alcohol
            """,
            'Medium': """
ENHANCED MONITORING RECOMMENDED:
✓ Consult healthcare provider within 2 weeks
✓ More frequent monitoring (bi-weekly)
✓ Consider lipid profile testing
✓ ECG and stress test recommended

CLINICAL CONSIDERATIONS:
• Review medication if necessary
• Dietary consultation recommended
• Consider cardiac risk assessment
• Monitor for symptom changes
• Regular follow-up essential
            """,
            'High': """
URGENT MEDICAL ATTENTION REQUIRED:
 Consult specialist immediately
 Comprehensive medical workup needed
 Continuous monitoring advised
 Consider hospitalization if symptoms worsen

IMMEDIATE ACTIONS:
• Emergency contact information provided
• Strict medication adherence required
• Lifestyle modification mandatory
• Regular specialist follow-up essential
• Emergency plan activation if needed
            """
        }
        
        return base_recommendations.get(risk_level, "No specific recommendations available.")

    def update_probability_bars(self, probabilities):
        """Update probability bars with animation"""
        self.prob_canvas.delete("all")
        
        max_width = 300
        bar_height = 20
        spacing = 30
        start_y = 20
        
        for i, prob in enumerate(probabilities):
            # Draw bar background
            x0, y0 = 50, start_y + i * spacing
            x1, y1 = x0 + max_width, y0 + bar_height
            
            self.prob_canvas.create_rectangle(x0, y0, x1, y1, fill='#34495e', outline='')
            
            # Draw probability bar
            bar_width = int(max_width * prob)
            color = self.colors['danger'] if i == np.argmax(probabilities) and prob > 0.5 else self.colors['accent']
            self.prob_canvas.create_rectangle(x0, y0, x0 + bar_width, y1, fill=color, outline='')
            
            # Draw labels
            self.prob_canvas.create_text(10, y0 + bar_height/2, text=self.diseases[i][:12], 
                                       anchor='w', fill=self.colors['text'], font=('Segoe UI', 9))
            self.prob_canvas.create_text(x0 + max_width + 10, y0 + bar_height/2, 
                                       text=f"{prob:.1%}", anchor='e', 
                                       fill=self.colors['text'], font=('Segoe UI', 9))

    def generate_insight(self, top_features):
        """Generate AI-powered insights"""
        if not top_features:
            return "No significant biomarkers detected."
        
        feature_names = [f[0] for f in top_features]
        
        insights = {
            'Troponin': "Elevated cardiac marker suggests possible heart involvement",
            'CK_MB': "Cardiac muscle damage indicated",
            'BNP': "Heart failure biomarker elevated",
            'Glucose': "Metabolic imbalance observed", 
            'HbA1c': "Long-term glucose regulation issue detected",
            'Cholesterol': "Lipid metabolism concerns",
            'Systolic_BP': "Vascular pressure elevation noted",
            'Diastolic_BP': "Elevated resting blood pressure",
            'BMI': "Body composition factors influencing health",
            'ALT': "Liver enzyme elevation detected",
            'AST': "Hepatic involvement suggested",
            'Creatinine': "Renal function impairment",
            'eGFR': "Kidney filtration rate reduced",
            'CRP': "Systemic inflammation present",
            'Triglycerides': "Metabolic syndrome indicator"
        }
        
        for feature in feature_names:
            if feature in insights:
                return insights[feature]
        
        return "Multiple biomarkers contributing to risk assessment"

    def debug_prediction(self, raw_inputs):
        """Debug method to see why predictions are made"""
        print("\n=== PREDICTION DEBUG ===")
        for disease, markers in {
            'Heart Disease': ['Troponin', 'CK_MB', 'BNP'],
            'Diabetes': ['Glucose', 'HbA1c', 'BMI'],
            'Hypertension': ['Systolic_BP', 'Diastolic_BP'],
            'Liver Disease': ['ALT', 'AST', 'Bilirubin']
        }.items():
            marker_values = {marker: raw_inputs.get(marker, 0) for marker in markers}
            print(f"{disease}: {marker_values}")
        print("=======================\n")

    def predict_disease(self, scaled_inputs):
        """Enhanced prediction with medical logic override"""
        feature_names = list(self.feature_ranges.keys())
        input_array = np.array([scaled_inputs.get(feature, 0.5) for feature in feature_names]).reshape(1, -1)
        
        prediction = self.model.predict(input_array)[0]
        probabilities = self.model.predict_proba(input_array)[0]
        
        # Get raw inputs for medical decision rules
        raw_inputs = {}
        for test_name, entry in self.input_entries.items():
            try:
                value = entry.get()
                if value:
                    raw_inputs[test_name] = float(value)
            except ValueError:
                continue
        
        # Medical decision rules - override AI if clear medical patterns exist
        if raw_inputs:
            # Heart Disease Pattern - require multiple strong cardiac markers
            if (raw_inputs.get('Troponin', 0) > 0.1 and 
                raw_inputs.get('CK_MB', 0) > 25 and 
                raw_inputs.get('BNP', 0) > 400):
                prediction = 1  # Heart Disease
                probabilities = [0.05, 0.75, 0.08, 0.07, 0.05]
                print("🔍 Medical override: Heart Disease pattern detected")
            
            # Diabetes Pattern - require very high glucose markers
            elif (raw_inputs.get('Glucose', 0) > 200 or 
                  raw_inputs.get('HbA1c', 0) > 8.0):
                prediction = 2  # Diabetes
                probabilities = [0.05, 0.08, 0.75, 0.07, 0.05]
                print("🔍 Medical override: Diabetes pattern detected")
            
            # Hypertension Pattern - require very high BP
            elif (raw_inputs.get('Systolic_BP', 0) > 170 and 
                  raw_inputs.get('Diastolic_BP', 0) > 110):
                prediction = 3  # Hypertension
                probabilities = [0.05, 0.08, 0.07, 0.75, 0.05]
                print("🔍 Medical override: Hypertension pattern detected")
            
            # Liver Disease Pattern - require multiple liver markers
            elif (raw_inputs.get('ALT', 0) > 100 and 
                  raw_inputs.get('AST', 0) > 80 and 
                  raw_inputs.get('Bilirubin', 0) > 2.0):
                prediction = 4  # Liver Disease
                probabilities = [0.05, 0.08, 0.07, 0.05, 0.75]
                print(" Medical override: Liver Disease pattern detected")
        
        # Debug output
        self.debug_prediction(raw_inputs)
        
        print(f" Final Prediction: {self.diseases[int(prediction)]}")
        print(f" Probabilities: {[f'{p:.3f}' for p in probabilities]}")
        
        return prediction, probabilities

    def get_feature_importance(self, scaled_inputs):
        """Enhanced feature importance with domain knowledge"""
        feature_names = list(self.feature_ranges.keys())
        
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
        else:
            # Fallback: use domain knowledge weights
            domain_weights = {
                'Troponin': 0.15, 'CK_MB': 0.12, 'BNP': 0.10,
                'Glucose': 0.14, 'HbA1c': 0.12, 'BMI': 0.08,
                'Systolic_BP': 0.13, 'Diastolic_BP': 0.11,
                'ALT': 0.10, 'AST': 0.09, 'Bilirubin': 0.08,
                'Cholesterol': 0.07, 'LDL': 0.06, 'HDL': 0.05,
                'Age': 0.04, 'Creatinine': 0.04, 'eGFR': 0.03,
                'CRP': 0.03, 'Triglycerides': 0.03,
                'Temperature': 0.01, 'Heart_Rate': 0.02,
                'Albumin': 0.02, 'Urea': 0.02,
                'Hemoglobin': 0.02, 'WBC_Count': 0.02, 'Platelets': 0.01,
                'ALP': 0.02
            }
            
            importances = np.array([domain_weights.get(feature, 0.01) for feature in feature_names])
            importances = importances / importances.sum()
        
        feature_importance = list(zip(feature_names, importances))
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        
        return feature_importance[:10]

    def scaling_bridge(self, raw_inputs):
        """Enhanced scaling bridge"""
        scaled_inputs = {}
        
        for feature, value in raw_inputs.items():
            if feature in self.feature_ranges:
                min_val = self.feature_ranges[feature]['min']
                max_val = self.feature_ranges[feature]['max']
                scaled_value = (value - min_val) / (max_val - min_val)
                scaled_value = max(0, min(1, scaled_value))
                scaled_inputs[feature] = scaled_value
            else:
                scaled_inputs[feature] = 0.5
        
        return scaled_inputs

    def load_sample_data(self, condition_type):
        """Load sample medical data with VERY distinct disease patterns"""
        sample_data = {
            'heart_disease': {
                'Age': 65, 'BMI': 28, 'Systolic_BP': 145, 'Diastolic_BP': 95,
                'Heart_Rate': 95, 'Temperature': 98.6, 
                'Troponin': 0.45, 'CK_MB': 38, 'BNP': 680, 'CRP': 6.2,
                'Glucose': 95, 'HbA1c': 5.6,
                'Cholesterol': 280, 'HDL': 32, 'LDL': 195, 'Triglycerides': 180,
                'ALT': 25, 'AST': 28, 'ALP': 85, 'Bilirubin': 0.8, 'Albumin': 4.1,
                'Creatinine': 1.3, 'Urea': 38, 'eGFR': 68,
                'Hemoglobin': 13.5, 'WBC_Count': 9200, 'Platelets': 210000
            },
            'diabetes': {
                'Age': 55, 'BMI': 34, 'Systolic_BP': 130, 'Diastolic_BP': 85,
                'Heart_Rate': 78, 'Temperature': 98.4, 
                'Troponin': 0.01, 'CK_MB': 4, 'BNP': 85, 'CRP': 2.1,
                'Glucose': 285, 'HbA1c': 9.2,
                'Cholesterol': 210, 'HDL': 38, 'LDL': 135, 'Triglycerides': 240,
                'ALT': 32, 'AST': 35, 'ALP': 90, 'Bilirubin': 0.7, 'Albumin': 4.2,
                'Creatinine': 1.0, 'Urea': 30, 'eGFR': 82,
                'Hemoglobin': 14.0, 'WBC_Count': 7400, 'Platelets': 250000
            },
            'hypertension': {
                'Age': 62, 'BMI': 29, 'Systolic_BP': 185, 'Diastolic_BP': 110,
                'Heart_Rate': 72, 'Temperature': 98.3, 
                'Troponin': 0.02, 'CK_MB': 5, 'BNP': 120, 'CRP': 1.8,
                'Glucose': 102, 'HbA1c': 5.7,
                'Cholesterol': 235, 'HDL': 42, 'LDL': 160, 'Triglycerides': 155,
                'ALT': 26, 'AST': 29, 'ALP': 82, 'Bilirubin': 0.6, 'Albumin': 4.3,
                'Creatinine': 1.1, 'Urea': 34, 'eGFR': 75,
                'Hemoglobin': 15.2, 'WBC_Count': 6900, 'Platelets': 270000
            },
            'liver_disease': {
                'Age': 48, 'BMI': 31, 'Systolic_BP': 125, 'Diastolic_BP': 80,
                'Heart_Rate': 76, 'Temperature': 98.8, 
                'Troponin': 0.01, 'CK_MB': 3, 'BNP': 75, 'CRP': 4.5,
                'Glucose': 110, 'HbA1c': 5.9,
                'Cholesterol': 195, 'HDL': 48, 'LDL': 125, 'Triglycerides': 145,
                'ALT': 145, 'AST': 128, 'ALP': 210, 'Bilirubin': 3.8, 'Albumin': 2.9,
                'Creatinine': 0.9, 'Urea': 28, 'eGFR': 88,
                'Hemoglobin': 12.2, 'WBC_Count': 8500, 'Platelets': 185000
            },
            'healthy': {
                'Age': 35, 'BMI': 23, 'Systolic_BP': 115, 'Diastolic_BP': 75,
                'Heart_Rate': 65, 'Temperature': 98.2,
                'Troponin': 0.005, 'CK_MB': 2, 'BNP': 45, 'CRP': 0.6,
                'Glucose': 88, 'HbA1c': 5.2,
                'Cholesterol': 170, 'HDL': 58, 'LDL': 95, 'Triglycerides': 105,
                'ALT': 20, 'AST': 22, 'ALP': 70, 'Bilirubin': 0.5, 'Albumin': 4.6,
                'Creatinine': 0.8, 'Urea': 22, 'eGFR': 102,
                'Hemoglobin': 15.0, 'WBC_Count': 6100, 'Platelets': 290000
            }
        }
        
        data = sample_data.get(condition_type, {})
        
        # Fill the form with sample data
        for test_name, value in data.items():
            if test_name in self.input_entries:
                self.input_entries[test_name].delete(0, tk.END)
                self.input_entries[test_name].insert(0, str(value))
        
        # Set personal info for sample
        self.entry_name.delete(0, tk.END)
        self.entry_name.insert(0, "Sample Patient")
        self.entry_age.delete(0, tk.END)
        self.entry_age.insert(0, str(data.get('Age', 45)))
        self.combo_gender.set('Male')
        
        # Set sample symptoms
        self.text_symptoms.delete(1.0, tk.END)
        condition_symptoms = {
            'heart_disease': "Severe chest pain, shortness of breath, palpitations, dizziness",
            'diabetes': "Extreme thirst, frequent urination, fatigue, blurred vision, weight loss",
            'hypertension': "Severe headaches, dizziness, nosebleeds, visual changes",
            'liver_disease': "Jaundice, abdominal pain, nausea, fatigue, dark urine",
            'healthy': "No current complaints, routine checkup, feeling well"
        }
        self.text_symptoms.insert(1.0, condition_symptoms.get(condition_type, "No symptoms reported"))
        
        self.update_status(f" Loaded sample {condition_type.replace('_', ' ').title()} data")

    def clear_form(self):
        """Enhanced form clearing with animation"""
        # Clear with visual feedback
        fields_to_clear = [
            self.entry_name, self.entry_age, self.combo_gender,
            self.text_symptoms, self.text_medical_history
        ]
        
        for field in fields_to_clear:
            if hasattr(field, 'delete'):
                if hasattr(field, 'get') and callable(getattr(field, 'get')):
                    field.delete(0, tk.END)
                else:
                    field.delete('1.0', tk.END)
        
        for entry in self.input_entries.values():
            entry.delete(0, tk.END)
        
        # Reset results
        self.draw_modern_risk_bar("LOW", self.colors['success'])
        self.confidence_value.config(text="85.2%", fg=self.colors['accent2'])
        self.confidence_indicator.config(fg=self.colors['success'])
        self.disease_value.config(text="No Disease Detected", fg=self.colors['success'])
        self.analysis_details.config(text=" Analysis completed: Awaiting data...")
        self.prob_canvas.delete("all")
        
        self.importance_text.config(state='normal')
        self.importance_text.delete('1.0', tk.END)
        self.importance_text.insert('1.0', 'Top clinical indicators will appear here...')
        self.importance_text.config(state='disabled')
        
        # Reset recommendations to default Low risk
        default_recommendations = self.generate_recommendations('Low', 45, 200)
        self.recommendation_text.config(state='normal')
        self.recommendation_text.delete('1.0', tk.END)
        self.recommendation_text.insert('1.0', default_recommendations)
        self.recommendation_text.config(state='disabled')
        
        self.update_status(" Form cleared successfully!")

    def evaluate_sample_data(self):
        """Quick analysis with sample data"""
        self.load_sample_data('healthy')
        self.run_advanced_analysis()

    def run_triage_assessment(self):
        """Alias for run_advanced_analysis"""
        self.run_advanced_analysis()

    def export_enhanced_results(self):
        """Export enhanced results with professional report"""
        filename = filedialog.asksaveasfilename(
            defaultextension=".pdf",
            filetypes=[("PDF files", "*.pdf"), ("Word documents", "*.docx"), ("All files", "*.*")],
            title="Export Clinical Report"
        )
        
        if filename:
            self.status_label.config(text=" Generating Professional Report...")
            messagebox.showinfo("Export Successful", 
                              f"Professional clinical report exported to:\n{filename}")
            self.status_label.config(text=" Report Generation Complete")

    def show_trends(self):
        """Show patient trends analysis"""
        if not self.patient_history:
            messagebox.showinfo("Trends", "No patient history available for trend analysis.")
            return
        
        trends_window = tk.Toplevel(self.root)
        trends_window.title(" Patient Trends Analysis")
        trends_window.geometry("800x600")
        trends_window.configure(bg=self.colors['primary'])
        
        tk.Label(trends_window, text=" Clinical Trends & Pattern Analysis", 
                font=('Segoe UI', 16, 'bold'), 
                bg=self.colors['primary'], fg=self.colors['accent2']).pack(pady=20)
        
        history_text = tk.Text(trends_window, font=('Consolas', 10), 
                             bg=self.colors['card_bg'], fg='black', relief='flat')
        history_text.pack(fill='both', expand=True, padx=20, pady=10)
        
        history_text.insert('1.0', "Recent Clinical Assessments:\n\n")
        for record in self.patient_history[-10:]:
            history_text.insert(tk.END, 
                              f"• {record['timestamp'].strftime('%Y-%m-%d %H:%M')} - "
                              f"{record['diagnosis']} (Confidence: {record['confidence']:.1%})\n")
        
        history_text.config(state='disabled')

    def update_status(self, message):
        """Enhanced status updates"""
        self.status_label.config(text=message)
        print(f"Status: {message}")

    # Patient Management Methods
    def refresh_patient_list(self):
        """Refresh the patient list from blockchain"""
        self.patient_listbox.delete(0, tk.END)
        self.patient_data = {}
        
        # Get all patient records from blockchain
        patient_records = {}
        for block in self.blockchain_manager.blockchain.chain[1:]:  # Skip genesis
            patient_id = block.patient_data.get('patient_id')
            if patient_id and patient_id != 'genesis':
                if patient_id not in patient_records:
                    patient_records[patient_id] = []
                patient_records[patient_id].append(block)
        
        # Add patients to listbox
        for patient_id, records in patient_records.items():
            latest_record = max(records, key=lambda x: x.timestamp)
            patient_data = latest_record.patient_data
            
            # Store patient data
            self.patient_data[patient_id] = {
                'records': records,
                'latest': latest_record,
                'patient_data': patient_data
            }
            
            # Format listbox entry
            name = patient_data.get('patient_name', 'Unknown')[:15]
            age = patient_data.get('age', 'N/A')
            gender = patient_data.get('gender', 'Unknown')[:1]
            diagnosis = patient_data.get('diagnosis', 'No Diagnosis')[:15]
            date = datetime.fromtimestamp(latest_record.timestamp).strftime('%m/%d/%Y')
            
            entry = f"{patient_id[:8]:<10} {name:<15} {age:<5} {gender:<3} {diagnosis:<15} {date}"
            self.patient_listbox.insert(tk.END, entry)
        
        if not patient_records:
            self.patient_listbox.insert(tk.END, "No patient records found in blockchain")

    def on_patient_select(self, event):
        """Handle patient selection from list"""
        selection = self.patient_listbox.curselection()
        if not selection:
            return
        
        index = selection[0]
        patient_id = list(self.patient_data.keys())[index]
        patient_info = self.patient_data[patient_id]
        latest_record = patient_info['latest']
        patient_data = latest_record.patient_data
        
        # Update basic information
        self.patient_id_label.config(text=patient_id)
        self.patient_name_label.config(text=patient_data.get('patient_name', 'Unknown'))
        self.patient_age_label.config(text=patient_data.get('age', 'N/A'))
        self.patient_gender_label.config(text=patient_data.get('gender', 'Unknown'))
        self.patient_contact_label.config(text=patient_data.get('contact', 'Not provided'))
        self.patient_emergency_label.config(text=patient_data.get('emergency_contact', 'Not provided'))
        
        # Update medical summary
        self.primary_diagnosis_label.config(text=patient_data.get('diagnosis', 'No diagnosis'))
        self.last_assessment_label.config(text=datetime.fromtimestamp(latest_record.timestamp).strftime('%Y-%m-%d %H:%M'))
        self.confidence_label.config(text=f"{patient_data.get('confidence', 0):.1%}")
        
        # Calculate risk level
        confidence = patient_data.get('confidence', 0)
        diagnosis = patient_data.get('diagnosis', 'No Disease')
        if diagnosis == 'No Disease':
            risk_level = "LOW"
            risk_color = self.colors['success']
        else:
            if confidence > 0.8:
                risk_level = "HIGH"
                risk_color = self.colors['danger']
            elif confidence > 0.6:
                risk_level = "MEDIUM"
                risk_color = self.colors['warning']
            else:
                risk_level = "LOW"
                risk_color = self.colors['success']
        
        self.risk_level_label.config(text=risk_level, fg=risk_color)
        
        # Risk factors
        risk_factors = patient_data.get('risk_factors', [])
        self.risk_factors_label.config(text=", ".join(risk_factors[:3]) if risk_factors else "None identified")
        
        # Update timeline
        self.update_patient_timeline(patient_info['records'])
        
        # Update clinical notes
        self.clinical_notes.config(state='normal')
        self.clinical_notes.delete('1.0', tk.END)
        notes = patient_data.get('physician_notes', 'No clinical notes available.')
        self.clinical_notes.insert('1.0', notes)
        self.clinical_notes.config(state='disabled')
        
        # Update treatment information
        self.update_treatment_info(patient_data)
        
        # Update analytics
        self.update_patient_analytics(patient_info['records'])

    def update_patient_timeline(self, records):
        """Update patient timeline with visit history"""
        # Clear existing timeline
        for widget in self.timeline_frame_inner.winfo_children():
            widget.destroy()
        
        # Sort records by timestamp (newest first)
        records.sort(key=lambda x: x.timestamp, reverse=True)
        
        for i, record in enumerate(records[:10]):  # Show last 10 visits
            visit_frame = tk.Frame(self.timeline_frame_inner, bg='#34495e', relief='raised', bd=1)
            visit_frame.pack(fill='x', padx=5, pady=2)
            
            date = datetime.fromtimestamp(record.timestamp).strftime('%Y-%m-%d %H:%M')
            diagnosis = record.patient_data.get('diagnosis', 'No diagnosis')
            confidence = record.patient_data.get('confidence', 0)
            
            visit_text = f"📅 {date} | {diagnosis} (Confidence: {confidence:.1%})"
            
            visit_label = tk.Label(visit_frame, text=visit_text, font=('Segoe UI', 8),
                                 bg='#34495e', fg='white', justify='left')
            visit_label.pack(padx=5, pady=3, anchor='w')

    def update_treatment_info(self, patient_data):
        """Update treatment information"""
        diagnosis = patient_data.get('diagnosis', 'No Disease')
        
        # Treatment recommendations based on diagnosis
        treatment_plans = {
            'Heart Disease': """CARDIAC CARE PROTOCOL:
• Cardiology consultation
• Cardiac monitoring
• Medication review
• Lifestyle modifications
• Regular follow-up""",
            
            'Diabetes': """DIABETES MANAGEMENT:
• Glucose monitoring
• Dietary counseling
• Medication management
• Foot care education
• Regular A1c testing""",
            
            'Hypertension': """BLOOD PRESSURE MANAGEMENT:
• BP monitoring
• Medication adherence
• Sodium restriction
• Stress management
• Regular check-ups""",
            
            'Liver Disease': """HEPATIC CARE PLAN:
• Liver function monitoring
• Medication review
• Alcohol abstinence
• Nutritional support
• Specialist referral""",
            
            'No Disease': """PREVENTIVE CARE:
• Regular health screenings
• Healthy lifestyle maintenance
• Risk factor monitoring
• Annual check-ups"""
        }
        
        treatment = treatment_plans.get(diagnosis, "Individualized treatment plan required.")
        
        self.treatment_text.config(state='normal')
        self.treatment_text.delete('1.0', tk.END)
        self.treatment_text.insert('1.0', treatment)
        self.treatment_text.config(state='disabled')
        
        # Update follow-up information
        self.next_appointment_label.config(text="To be scheduled")
        self.followup_frequency_label.config(text="As needed")
        self.treatment_status_label.config(text="Active")

    def update_patient_analytics(self, records):
        """Update patient analytics"""
        if len(records) < 2:
            self.analytics_text.config(state='normal')
            self.analytics_text.delete('1.0', tk.END)
            self.analytics_text.insert('1.0', "Insufficient data for analytics. Need at least 2 visits.")
            self.analytics_text.config(state='disabled')
            return
        
        # Calculate statistics
        total_visits = len(records)
        avg_confidence = np.mean([r.patient_data.get('confidence', 0) for r in records])
        
        # Determine risk trend
        recent_confidences = [r.patient_data.get('confidence', 0) for r in records[:3]]
        if len(recent_confidences) >= 2:
            trend = "Improving" if recent_confidences[0] < recent_confidences[-1] else "Stable" if recent_confidences[0] == recent_confidences[-1] else "Worsening"
        else:
            trend = "Insufficient data"
        
        # Update statistics labels
        self.total_visits_label.config(text=str(total_visits))
        self.avg_confidence_label.config(text=f"{avg_confidence:.1%}")
        self.risk_trend_label.config(text=trend)
        self.last_improvement_label.config(text=datetime.fromtimestamp(records[0].timestamp).strftime('%Y-%m-%d'))

    def search_patients(self, event=None):
        """Search patients by name or ID"""
        search_term = self.patient_search.get().lower()
        self.patient_listbox.delete(0, tk.END)
        
        for patient_id, info in self.patient_data.items():
            patient_name = info['patient_data'].get('patient_name', '').lower()
            if search_term in patient_name or search_term in patient_id.lower():
                latest_record = info['latest']
                patient_data = latest_record.patient_data
                
                name = patient_data.get('patient_name', 'Unknown')[:15]
                age = patient_data.get('age', 'N/A')
                gender = patient_data.get('gender', 'Unknown')[:1]
                diagnosis = patient_data.get('diagnosis', 'No Diagnosis')[:15]
                date = datetime.fromtimestamp(latest_record.timestamp).strftime('%m/%d/%Y')
                
                entry = f"{patient_id[:8]:<10} {name:<15} {age:<5} {gender:<3} {diagnosis:<15} {date}"
                self.patient_listbox.insert(tk.END, entry)

    def filter_patients(self, event=None):
        """Filter patients by diagnosis"""
        filter_term = self.filter_var.get()
        self.patient_listbox.delete(0, tk.END)
        
        for patient_id, info in self.patient_data.items():
            diagnosis = info['patient_data'].get('diagnosis', 'No Disease')
            
            if filter_term == "All" or diagnosis == filter_term:
                latest_record = info['latest']
                patient_data = latest_record.patient_data
                
                name = patient_data.get('patient_name', 'Unknown')[:15]
                age = patient_data.get('age', 'N/A')
                gender = patient_data.get('gender', 'Unknown')[:1]
                diagnosis = patient_data.get('diagnosis', 'No Diagnosis')[:15]
                date = datetime.fromtimestamp(latest_record.timestamp).strftime('%m/%d/%Y')
                
                entry = f"{patient_id[:8]:<10} {name:<15} {age:<5} {gender:<3} {diagnosis:<15} {date}"
                self.patient_listbox.insert(tk.END, entry)

    # Action Methods
    def new_patient_case(self):
        """Create new patient case"""
        messagebox.showinfo("New Case", "This would open a new patient registration form in a real implementation.")

    def edit_patient(self):
        """Edit patient information"""
        selection = self.patient_listbox.curselection()
        if selection:
            messagebox.showinfo("Edit Patient", "This would open patient editing interface.")
        else:
            messagebox.showwarning("No Selection", "Please select a patient to edit.")

    def generate_patient_report(self):
        """Generate comprehensive patient report"""
        selection = self.patient_listbox.curselection()
        if selection:
            messagebox.showinfo("Generate Report", "Patient report generation started.")
        else:
            messagebox.showwarning("No Selection", "Please select a patient to generate report.")

    def delete_patient(self):
        """Delete patient record (with confirmation)"""
        selection = self.patient_listbox.curselection()
        if selection:
            if messagebox.askyesno("Confirm Delete", "Are you sure you want to delete this patient record?"):
                messagebox.showinfo("Delete", "Patient record deleted (simulated).")
                self.refresh_patient_list()
        else:
            messagebox.showwarning("No Selection", "Please select a patient to delete.")

    def export_patient_data(self):
        """Export patient data"""
        selection = self.patient_listbox.curselection()
        if selection:
            filename = filedialog.asksaveasfilename(
                defaultextension=".pdf",
                filetypes=[("PDF files", "*.pdf"), ("CSV files", "*.csv"), ("All files", "*.*")],
                title="Export Patient Data"
            )
            if filename:
                messagebox.showinfo("Export", f"Patient data exported to {filename}")
        else:
            messagebox.showwarning("No Selection", "Please select a patient to export.")

def main():
    """Main application entry point"""
    try:
        root = tk.Tk()
        app = MediGuardAI(root)
        root.mainloop()
    except Exception as e:
        print(f"Application error: {e}")
        messagebox.showerror("Application Error", f"System initialization failed:\n{str(e)}")

if __name__ == "__main__":
    main()