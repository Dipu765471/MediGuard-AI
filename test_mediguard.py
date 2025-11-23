from mediguard_core import MediGuardAI
import json
import datetime

def test_multiple_patients():
    """Test the system with multiple patient scenarios"""
    print("🧪 Testing MediGuard AI with Multiple Patient Scenarios")
    print("=" * 60)
    
    mediguard = MediGuardAI()
    mediguard.initialize_model()
    
    # Test cases representing different clinical scenarios
    test_patients = {
        "Cardiac_Risk": {
            'Age': 68,
            'Gender': 1,
            'BMI': 26.0,
            'Glucose': 110,
            'Insulin': 8.0,
            'HOMA': 2.2,
            'Leptin': 18.0,
            'Adiponectin': 12.0,
            'Resistin': 15.0,
            'MCP.1': 350.0,
            'Troponin': 0.07,
            'CRP': 6.2,
            'Cholesterol': 265,
            'HDL': 38,
            'LDL': 190,
            'Triglycerides': 180,
            'ALT': 28,
            'AST': 25,
            'ALP': 85,
            'Bilirubin': 0.9,
            'Creatinine': 1.1,
            'Urea': 28,
            'WBC': 7.8,
            'RBC': 4.9
        },
        "Diabetic_Risk": {
            'Age': 52,
            'Gender': 0,
            'BMI': 32.5,
            'Glucose': 185,
            'Insulin': 22.0,
            'HOMA': 10.1,
            'Leptin': 45.0,
            'Adiponectin': 6.5,
            'Resistin': 25.0,
            'MCP.1': 480.0,
            'Troponin': 0.02,
            'CRP': 3.2,
            'Cholesterol': 220,
            'HDL': 35,
            'LDL': 140,
            'Triglycerides': 280,
            'ALT': 35,
            'AST': 32,
            'ALP': 95,
            'Bilirubin': 0.7,
            'Creatinine': 0.9,
            'Urea': 22,
            'WBC': 8.2,
            'RBC': 4.6
        },
        "Healthy_Control": {
            'Age': 35,
            'Gender': 1,
            'BMI': 23.5,
            'Glucose': 92,
            'Insulin': 6.5,
            'HOMA': 1.5,
            'Leptin': 12.0,
            'Adiponectin': 18.0,
            'Resistin': 8.0,
            'MCP.1': 280.0,
            'Troponin': 0.01,
            'CRP': 1.2,
            'Cholesterol': 180,
            'HDL': 55,
            'LDL': 110,
            'Triglycerides': 95,
            'ALT': 22,
            'AST': 20,
            'ALP': 65,
            'Bilirubin': 0.6,
            'Creatinine': 0.8,
            'Urea': 18,
            'WBC': 6.5,
            'RBC': 5.1
        }
    }
    
    results = {}
    
    for scenario, patient_data in test_patients.items():
        print(f"\n🔍 Analyzing {scenario} patient...")
        result = mediguard.predict_disease(patient_data)
        mediguard.log_prediction(f"TEST_{scenario}", result, patient_data)
        
        results[scenario] = result
        
        # Print summary
        print(f"   Prediction: {result['prediction']}")
        print(f"   Confidence: {result['confidence']:.1%}")
        print(f"   Risk Level: {result['risk_level']}")
        
        if result['warnings']:
            print(f"   Warnings: {len(result['warnings'])}")
    
    return mediguard, results

def export_results(mediguard, results):
    """Export results to JSON file"""
    output_data = {
        'test_timestamp': datetime.datetime.now().isoformat(),
        'system_integrity': mediguard.verify_system_integrity(),
        'predictions': results,
        'audit_trail_stats': mediguard.get_audit_trail().describe().to_dict()
    }
    
    with open('mediguard_test_results.json', 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\n💾 Results exported to 'mediguard_test_results.json'")

if __name__ == "__main__":
    # Run comprehensive test
    mediguard, results = test_multiple_patients()
    
    # Show blockchain statistics
    print(f"\n⛓️ BLOCKCHAIN STATISTICS:")
    stats = mediguard.blockchain_logger.get_statistics()
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Export results
    export_results(mediguard, results)
    
    print(f"\n🎯 MediGuard AI Testing Complete!")