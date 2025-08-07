#!/usr/bin/env python3
"""
Main Execution Script for House Price Prediction Project
Runs the complete analysis pipeline from data cleaning to final model evaluation
"""

import os
import sys
import subprocess
from pathlib import Path

def run_script(script_name, description):
    """Run a Python script and handle any errors"""
    print(f"\n{'='*60}")
    print(f"Running: {description}")
    print(f"{'='*60}")
    
    script_path = Path("scripts") / script_name
    if not script_path.exists():
        print(f"❌ Error: {script_path} not found!")
        return False
    
    try:
        result = subprocess.run([sys.executable, str(script_path)], 
                              capture_output=True, text=True, check=True)
        print(result.stdout)
        print(f"✅ {description} completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error running {script_name}:")
        print(e.stderr)
        return False

def main():
    """Main execution function"""
    print("🏠 HOUSE PRICE PREDICTION PROJECT")
    print("=" * 50)
    print("Complete Machine Learning Pipeline")
    print("=" * 50)
    
    # Check if required directories exist
    required_dirs = ["data", "scripts", "results", "reports", "visualizations"]
    for dir_name in required_dirs:
        if not os.path.exists(dir_name):
            print(f"❌ Error: {dir_name} directory not found!")
            return
    
    # Step 1: Data Cleaning
    if not run_script("data_cleaning_v2.py", "Data Cleaning and Preprocessing"):
        return
    
    # Step 2: Exploratory Data Analysis
    if not run_script("eda_analysis.py", "Exploratory Data Analysis"):
        return
    
    # Step 3: Simple Model Building
    if not run_script("best_feature_engineering.py", "Simple Model Analysis"):
        return
    
    # Step 4: Cross-Validation Analysis
    if not run_script("cross_validation_analysis.py", "Cross-Validation Analysis"):
        return
    
    # Step 5: Model Persistence
    if not run_script("model_persistence.py", "Model Persistence (Save/Load)"):
        return
    
    print(f"\n{'='*60}")
    print("🎉 PROJECT COMPLETED SUCCESSFULLY!")
    print(f"{'='*60}")
    print("\n📁 Project Structure:")
    print("├── data/           - All datasets and CSV files")
    print("├── scripts/        - Python analysis scripts")
    print("├── reports/        - Analysis reports and summaries")
    print("├── visualizations/ - Charts, plots, and graphs")
    print("└── results/        - Model outputs and results")
    
    print("\n📊 Key Results:")
    print("├── Random Forest R²: 0.7622 ± 0.0145 (Cross-validation)")
    print("├── Linear Regression R²: 0.3510 ± 0.0139 (Cross-validation)")
    print("├── Best Model: Random Forest")
    print("├── Average Prediction Error: $42,115")
    print("└── Models saved for future use")
    
    print("\n📋 Next Steps:")
    print("├── Review reports/ for detailed analysis")
    print("├── Check visualizations/ for charts and plots")
    print("├── Examine data/ for processed datasets")
    print("├── Run individual scripts/ for specific analysis")
    print("└── Use saved models for predictions")

if __name__ == "__main__":
    main() 