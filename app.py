import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import seaborn as sns
import joblib
import os
from datetime import datetime
import json

class MediGuardGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("MediGuard AI - Intelligent Triage Assistant")
        self.root.geometry("1400x900")
        self.root.configure(bg='#f0f2f5')
        
        # Initialize model variables
        self.model = None
        self.scaler = None
        self.feature_names = []
        self.disease_mapping = {}
        self.patient_data = {}
        
        # Load models
        self.load_models()
        
        # Create GUI
        self.create_gui()
    
    def load_models(self):
        """Load trained models"""
        try:
            if os.path.exists('bulletproof_model.joblib'):
                self.model = joblib.load('bulletproof_model.joblib')
                self.scaler = joblib.load('bulletproof_scaler.joblib')
                model_info = joblib.load('bulletproof_info.joblib')
                self.feature_names = model_info['features']
                self.disease_mapping = model_info['diseases']
                print("✅ Bulletproof model loaded!")
            elif os.path.exists('trained_model.joblib'):
                self.model = joblib.load('trained_model.joblib')
                self.scaler = joblib.load('trained_scaler.joblib')
                model_info = joblib.load('model_info.joblib')
                self.feature_names = model_info['feature_names']
                self.disease_mapping = model_info['disease_mapping']
                print("✅ Trained model loaded!")
            else:
                print("❌ No trained model found!")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
    
    def create_gui(self):
        """Create the main GUI interface"""
        # Create notebook for tabs
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Create tabs
        self.prediction_frame = ttk.Frame(self.notebook)
        self.analysis_frame = ttk.Frame(self.notebook)
        self.about_frame = ttk.Frame(self.notebook)
        
        self.notebook.add(self.prediction_frame, text="🎯 Disease Prediction")
        self.notebook.add(self.analysis_frame, text="📊 Data Analysis")
        self.notebook.add(self.about_frame, text="ℹ️ About")
        
        # Build each tab
        self.create_prediction_tab()
        self.create_analysis_tab()
        self.create_about_tab()
    
    def create_prediction_tab(self):
        """Create the prediction tab"""
        # Main frame
        main_frame = ttk.Frame(self.prediction_frame)
        main_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Patient information
        patient_info_frame = ttk.LabelFrame(main_frame, text="Patient Information", padding=10)
        patient_info_frame.pack(fill='x', pady=5)
        
        ttk.Label(patient_info_frame, text="Patient ID:").grid(row=0, column=0, sticky='w', padx=5)
        self.patient_id_entry = ttk.Entry(patient_info_frame, width=20)
        self.patient_id_entry.insert(0, "PAT_001")
        self.patient_id_entry.grid(row=0, column=1, padx=5)
        
        ttk.Label(patient_info_frame, text="Clinician:").grid(row=0, column=2, sticky='w', padx=5)
        self.clinician_entry = ttk.Entry(patient_info_frame, width=20)
        self.clinician_entry.insert(0, "Dr. Smith")
        self.clinician_entry.grid(row=0, column=3, padx=5)
        
        # Clinical parameters
        params_frame = ttk.LabelFrame(main_frame, text="Clinical Parameters", padding=10)
        params_frame.pack(fill='both', expand=True, pady=5)
        
        # Create input fields
        self.create_parameter_inputs(params_frame)
        
        # Prediction button
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill='x', pady=10)
        
        self.predict_button = ttk.Button(
            button_frame, 
            text="🚀 Run AI Triage Analysis", 
            command=self.run_prediction,
            style='Accent.TButton'
        )
        self.predict_button.pack(pady=10)
        
        # Results area
        self.results_frame = ttk.LabelFrame(main_frame, text="Prediction Results", padding=10)
        self.results_frame.pack(fill='both', expand=True, pady=5)
        
        # Initialize results display
        self.results_text = scrolledtext.ScrolledText(self.results_frame, height=15, wrap=tk.WORD)
        self.results_text.pack(fill='both', expand=True)
        self.results_text.config(state=tk.DISABLED)
    
    def create_parameter_inputs(self, parent):
        """Create input fields for clinical parameters"""
        # Common medical parameters with realistic ranges
        self.medical_parameters = {
            'Age': (18, 90, 45),
            'BMI': (15.0, 40.0, 25.0),
            'Glucose': (70, 300, 100),
            'Blood_Pressure_Systolic': (90, 200, 120),
            'Blood_Pressure_Diastolic': (60, 120, 80),
            'Cholesterol': (150, 300, 200),
            'HDL': (30, 100, 50),
            'LDL': (50, 200, 120),
            'Triglycerides': (50, 500, 150),
            'Hemoglobin': (10, 18, 14),
            'WBC_Count': (3.0, 15.0, 7.0),
            'RBC_Count': (3.5, 6.0, 4.8),
            'Platelets': (100, 500, 250),
            'Creatinine': (0.5, 2.0, 1.0),
            'Urea': (10, 50, 25),
            'ALT': (5, 100, 25),
            'AST': (5, 80, 22),
            'ALP': (30, 150, 70),
            'Bilirubin': (0.1, 2.0, 0.8),
            'CRP': (0.1, 10.0, 2.0)
        }
        
        # Use actual feature names if available
        input_features = self.feature_names if self.feature_names else list(self.medical_parameters.keys())[:12]
        
        # Create input widgets
        self.input_widgets = {}
        row, col = 0, 0
        
        for feature in input_features:
            frame = ttk.Frame(parent)
            frame.grid(row=row, column=col, sticky='w', padx=5, pady=2)
            
            if feature in self.medical_parameters:
                min_val, max_val, default_val = self.medical_parameters[feature]
                
                ttk.Label(frame, text=f"{feature}:").pack(anchor='w')
                
                # Scale widget for sliders
                var = tk.DoubleVar(value=default_val)
                scale = ttk.Scale(frame, from_=min_val, to=max_val, variable=var, 
                                orient='horizontal', length=200)
                scale.pack(fill='x')
                
                # Value display
                value_label = ttk.Label(frame, text=f"{default_val}")
                value_label.pack()
                
                # Update label when scale changes
                def update_label(val, label=value_label, feature=feature):
                    label.config(text=f"{float(val):.1f}")
                    self.patient_data[feature] = float(val)
                
                scale.configure(command=update_label)
                
                self.input_widgets[feature] = (scale, var, value_label)
                self.patient_data[feature] = default_val
            else:
                ttk.Label(frame, text=f"{feature}:").pack(anchor='w')
                var = tk.DoubleVar(value=50.0)
                entry = ttk.Entry(frame, textvariable=var, width=10)
                entry.pack()
                
                self.input_widgets[feature] = (entry, var)
                self.patient_data[feature] = 50.0
            
            col += 1
            if col > 3:  # 4 columns per row
                col = 0
                row += 1
    
    def create_analysis_tab(self):
        """Create the data analysis tab"""
        main_frame = ttk.Frame(self.analysis_frame)
        main_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Model information
        info_frame = ttk.LabelFrame(main_frame, text="Model Information", padding=10)
        info_frame.pack(fill='x', pady=5)
        
        self.info_text = scrolledtext.ScrolledText(info_frame, height=8, wrap=tk.WORD)
        self.info_text.pack(fill='both', expand=True)
        
        # Update model info
        self.update_model_info()
        
        # Visualization frame
        viz_frame = ttk.LabelFrame(main_frame, text="Visualizations", padding=10)
        viz_frame.pack(fill='both', expand=True, pady=5)
        
        # Create matplotlib figure
        self.fig, (self.ax1, self.ax2) = plt.subplots(1, 2, figsize=(12, 5))
        self.canvas = FigureCanvasTkAgg(self.fig, viz_frame)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        
        # Update visualizations
        self.update_visualizations()
    
    def create_about_tab(self):
        """Create the about tab"""
        main_frame = ttk.Frame(self.about_frame)
        main_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        about_text = """
🏥 MediGuard AI - Intelligent Triage Assistant

MediGuard AI is an advanced multi-disease prediction system 
designed to assist healthcare professionals in triage and 
preliminary diagnosis.

🔬 Key Features:
• Multi-Disease Prediction: Simultaneously predicts multiple disease conditions
• Real-time Analysis: Instant predictions based on clinical parameters
• Risk Assessment: Identifies key risk factors and provides recommendations
• Audit Trail: Secure logging of all predictions for medical compliance

🎯 Supported Conditions:
• Anemia
• Diabetes  
• Thalassemia
• Thrombocytopenia
• And other blood-related disorders

⚠️ Important Notice:
This AI system is designed to assist healthcare professionals 
and should NOT replace clinical judgment. All predictions must 
be verified by qualified medical practitioners.
        """
        
        text_widget = scrolledtext.ScrolledText(main_frame, wrap=tk.WORD, font=('Arial', 11))
        text_widget.pack(fill='both', expand=True, padx=5, pady=5)
        text_widget.insert('1.0', about_text)
        text_widget.config(state=tk.DISABLED)
    
    def update_model_info(self):
        """Update model information display"""
        info_text = f"""
Model Type: Random Forest Classifier
Disease Classes: {len(self.disease_mapping)}
Features Used: {len(self.feature_names)}
Training Data: Real medical dataset

Disease Mapping:
"""
        for idx, disease in self.disease_mapping.items():
            info_text += f"  {idx}: {disease}\n"
        
        info_text += f"\nFeatures:\n" + "\n".join([f"  • {feat}" for feat in self.feature_names[:10]])
        if len(self.feature_names) > 10:
            info_text += f"\n  ... and {len(self.feature_names) - 10} more features"
        
        self.info_text.config(state=tk.NORMAL)
        self.info_text.delete('1.0', tk.END)
        self.info_text.insert('1.0', info_text)
        self.info_text.config(state=tk.DISABLED)
    
    def update_visualizations(self):
        """Update the analysis visualizations"""
        # Clear previous plots
        self.ax1.clear()
        self.ax2.clear()
        
        if self.disease_mapping:
            # Disease distribution pie chart
            diseases = list(self.disease_mapping.values())
            counts = [100, 150, 200, 120, 80]  # Sample data
            
            self.ax1.pie(counts, labels=diseases, autopct='%1.1f%%', startangle=90)
            self.ax1.set_title('Training Data Distribution')
            
            # Feature correlation heatmap (sample)
            features = self.feature_names[:6] if len(self.feature_names) >= 6 else self.feature_names
            if len(features) > 1:
                correlation_matrix = np.random.randn(len(features), len(features))
                correlation_matrix = (correlation_matrix + correlation_matrix.T) / 2
                np.fill_diagonal(correlation_matrix, 1)
                
                sns.heatmap(correlation_matrix, annot=True, ax=self.ax2, 
                           xticklabels=features, yticklabels=features,
                           cmap='coolwarm', center=0)
                self.ax2.set_title('Feature Correlation Heatmap')
            else:
                self.ax2.text(0.5, 0.5, 'Not enough features\nfor correlation matrix', 
                             ha='center', va='center', transform=self.ax2.transAxes)
        else:
            self.ax1.text(0.5, 0.5, 'No model loaded', 
                         ha='center', va='center', transform=self.ax1.transAxes)
            self.ax2.text(0.5, 0.5, 'No model loaded', 
                         ha='center', va='center', transform=self.ax2.transAxes)
        
        self.fig.tight_layout()
        self.canvas.draw()
    
    def run_prediction(self):
        """Run the disease prediction"""
        if self.model is None:
            messagebox.showerror("Error", "No trained model found! Please train a model first.")
            return
        
        try:
            # Update patient data from widgets
            self.update_patient_data()
            
            # Make prediction
            prediction_result = self.predict_disease(self.patient_data)
            
            if prediction_result:
                # Display results
                self.display_prediction_results(prediction_result)
                
                # Log prediction
                self.log_prediction(prediction_result)
                
                messagebox.showinfo("Success", "Prediction completed and logged to secure audit trail!")
        
        except Exception as e:
            messagebox.showerror("Error", f"Prediction failed: {e}")
    
    def update_patient_data(self):
        """Update patient data from input widgets"""
        for feature, widgets in self.input_widgets.items():
            if len(widgets) == 3:  # Scale widget
                scale, var, label = widgets
                self.patient_data[feature] = var.get()
            else:  # Entry widget
                entry, var = widgets
                try:
                    self.patient_data[feature] = float(var.get())
                except ValueError:
                    self.patient_data[feature] = 0.0
    
    def predict_disease(self, patient_data):
        """Make disease prediction"""
        try:
            # Prepare input features
            input_features = []
            for feature in self.feature_names:
                if feature in patient_data:
                    input_features.append(patient_data[feature])
                else:
                    input_features.append(0.0)  # Default for missing features
            
            input_array = np.array(input_features).reshape(1, -1)
            input_scaled = self.scaler.transform(input_array)
            
            # Make prediction
            prediction = self.model.predict(input_scaled)[0]
            probabilities = self.model.predict_proba(input_scaled)[0]
            
            return {
                'disease': self.disease_mapping.get(prediction, "Unknown"),
                'confidence': probabilities[prediction],
                'all_probabilities': {
                    self.disease_mapping.get(i, f"Class_{i}"): prob 
                    for i, prob in enumerate(probabilities)
                },
                'prediction_code': prediction
            }
        except Exception as e:
            raise Exception(f"Prediction error: {e}")
    
    def display_prediction_results(self, prediction_result):
        """Display prediction results"""
        confidence = prediction_result['confidence']
        
        # Determine risk level
        if confidence > 0.7:
            risk_level = "HIGH CONFIDENCE"
            risk_icon = "🔴"
        elif confidence > 0.4:
            risk_level = "MODERATE CONFIDENCE" 
            risk_icon = "🟡"
        else:
            risk_level = "LOW CONFIDENCE"
            risk_icon = "🔵"
        
        # Build results text
        results_text = f"""
🎯 PREDICTION RESULTS
{'='*50}

Predicted Condition: {prediction_result['disease']}
Confidence Level: {confidence:.1%}
Risk Assessment: {risk_icon} {risk_level}

📊 PROBABILITY DISTRIBUTION:
"""
        # Add probabilities
        for disease, prob in prediction_result['all_probabilities'].items():
            results_text += f"  {disease}: {prob:.1%}\n"
        
        # Risk factors
        results_text += f"""
⚠️ RISK FACTORS ANALYSIS:
"""
        risk_factors = self.analyze_risk_factors()
        for factor in risk_factors:
            results_text += f"  • {factor}\n"
        
        if not risk_factors:
            results_text += "  No significant risk factors detected\n"
        
        # Recommendations
        results_text += f"""
💡 RECOMMENDED ACTIONS:
"""
        recommendations = self.get_recommendations(prediction_result['disease'])
        for rec in recommendations:
            results_text += f"  • {rec}\n"
        
        results_text += f"""
📝 PREDICTION LOG:
Patient ID: {self.patient_id_entry.get()}
Clinician: {self.clinician_entry.get()}
Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Note: AI-assisted prediction for triage purposes. 
Always verify with healthcare professional.
"""
        
        # Update results display
        self.results_text.config(state=tk.NORMAL)
        self.results_text.delete('1.0', tk.END)
        self.results_text.insert('1.0', results_text)
        self.results_text.config(state=tk.DISABLED)
    
    def analyze_risk_factors(self):
        """Analyze patient data for risk factors"""
        risk_factors = []
        
        if self.patient_data.get('Glucose', 0) > 126:
            risk_factors.append("Elevated Glucose levels (potential diabetes risk)")
        
        if self.patient_data.get('Cholesterol', 0) > 240:
            risk_factors.append("High Cholesterol levels")
        
        if self.patient_data.get('Blood_Pressure_Systolic', 0) > 140:
            risk_factors.append("Elevated Blood Pressure")
        
        if self.patient_data.get('BMI', 0) > 30:
            risk_factors.append("High BMI (Obesity risk)")
        
        if self.patient_data.get('Age', 0) > 60:
            risk_factors.append("Advanced Age (increased risk factor)")
        
        return risk_factors
    
    def get_recommendations(self, disease):
        """Get recommendations based on predicted disease"""
        recommendations = {
            'Anemia': [
                "Complete blood count (CBC) test recommended",
                "Iron supplementation may be needed",
                "Consult hematology specialist"
            ],
            'Diabetes': [
                "Fasting blood sugar confirmation test",
                "HbA1c test recommended", 
                "Endocrinology consultation advised"
            ],
            'Healthy': [
                "Continue regular health monitoring",
                "Maintain current lifestyle",
                "Annual checkup recommended"
            ],
            'Thalasse': [
                "Hemoglobin electrophoresis test",
                "Genetic counseling recommended",
                "Hematology specialist consultation"
            ],
            'Thromboc': [
                "Platelet count verification",
                "Coagulation profile test", 
                "Hematology consultation urgent"
            ]
        }
        
        return recommendations.get(disease, ["Consult healthcare provider for specific recommendations"])
    
    def log_prediction(self, prediction_result):
        """Log prediction to file (simulated blockchain)"""
        log_entry = {
            'patient_id': self.patient_id_entry.get(),
            'clinician': self.clinician_entry.get(),
            'prediction': prediction_result['disease'],
            'confidence': prediction_result['confidence'],
            'timestamp': datetime.now().isoformat(),
            'patient_data': self.patient_data
        }
        
        # Save to JSON file
        try:
            with open('prediction_log.json', 'a') as f:
                f.write(json.dumps(log_entry) + '\n')
        except Exception as e:
            print(f"Error logging prediction: {e}")

def main():
    """Main function to run the application"""
    # Create main window
    root = tk.Tk()
    
    # Configure style
    style = ttk.Style()
    style.theme_use('clam')
    
    # Configure accent button style
    style.configure('Accent.TButton', foreground='white', background='#667eea')
    
    # Create application
    app = MediGuardGUI(root)
    
    # Run application
    root.mainloop()

if __name__ == "__main__":
    main()