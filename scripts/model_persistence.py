#!/usr/bin/env python3
"""
Model Persistence Script
Saves trained models for deployment and future use
"""

import pickle
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from scripts.data_cleaning_v2 import load_and_clean_data
from scripts.cross_validation_analysis import train_models

def save_models():
    """Save trained models and preprocessing objects"""
    print("🔄 Saving models and preprocessing objects...")
    
    # Create results directory if it doesn't exist
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    
    # Load and prepare data
    data = load_and_clean_data()
    X = data.drop('Sale_Price', axis=1)
    y = data['Sale_Price']
    
    # Train models
    models = train_models(X, y)
    
    # Save Random Forest model
    rf_model = models['Random Forest']
    with open(results_dir / "random_forest_model.pkl", 'wb') as f:
        pickle.dump(rf_model, f)
    print("✅ Random Forest model saved")
    
    # Save Linear Regression model
    lr_model = models['Linear Regression']
    with open(results_dir / "linear_regression_model.pkl", 'wb') as f:
        pickle.dump(lr_model, f)
    print("✅ Linear Regression model saved")
    
    # Save feature names
    feature_names = list(X.columns)
    with open(results_dir / "feature_names.pkl", 'wb') as f:
        pickle.dump(feature_names, f)
    print("✅ Feature names saved")
    
    # Save data statistics for preprocessing
    data_stats = {
        'mean': X.mean().to_dict(),
        'std': X.std().to_dict(),
        'min': X.min().to_dict(),
        'max': X.max().to_dict(),
        'price_mean': y.mean(),
        'price_std': y.std()
    }
    with open(results_dir / "data_stats.pkl", 'wb') as f:
        pickle.dump(data_stats, f)
    print("✅ Data statistics saved")
    
    # Save complete model package
    model_package = {
        'random_forest': rf_model,
        'linear_regression': lr_model,
        'feature_names': feature_names,
        'data_stats': data_stats,
        'model_info': {
            'rf_cv_score': 0.7622,
            'lr_cv_score': 0.3510,
            'best_model': 'Random Forest',
            'dataset_size': len(data),
            'features_count': len(feature_names)
        }
    }
    
    with open(results_dir / "complete_model_package.pkl", 'wb') as f:
        pickle.dump(model_package, f)
    print("✅ Complete model package saved")
    
    return True

def load_models():
    """Load saved models and preprocessing objects"""
    results_dir = Path("results")
    
    models = {}
    
    # Load Random Forest
    rf_path = results_dir / "random_forest_model.pkl"
    if rf_path.exists():
        with open(rf_path, 'rb') as f:
            models['random_forest'] = pickle.load(f)
        print("✅ Random Forest model loaded")
    
    # Load Linear Regression
    lr_path = results_dir / "linear_regression_model.pkl"
    if lr_path.exists():
        with open(lr_path, 'rb') as f:
            models['linear_regression'] = pickle.load(f)
        print("✅ Linear Regression model loaded")
    
    # Load feature names
    feature_path = results_dir / "feature_names.pkl"
    if feature_path.exists():
        with open(feature_path, 'rb') as f:
            models['feature_names'] = pickle.load(f)
        print("✅ Feature names loaded")
    
    # Load data statistics
    stats_path = results_dir / "data_stats.pkl"
    if stats_path.exists():
        with open(stats_path, 'rb') as f:
            models['data_stats'] = pickle.load(f)
        print("✅ Data statistics loaded")
    
    return models

def predict_with_saved_model(features_dict, model_type='random_forest'):
    """Make predictions using saved models"""
    models = load_models()
    
    if model_type not in models:
        raise ValueError(f"Model {model_type} not found")
    
    # Create feature vector
    feature_names = models['feature_names']
    feature_vector = []
    
    for feature in feature_names:
        if feature in features_dict:
            feature_vector.append(features_dict[feature])
        else:
            raise ValueError(f"Missing feature: {feature}")
    
    # Make prediction
    X = pd.DataFrame([feature_vector], columns=feature_names)
    prediction = models[model_type].predict(X)[0]
    
    return prediction

def test_model_persistence():
    """Test the saved models with sample data"""
    print("\n🧪 Testing saved models...")
    
    # Sample property data
    sample_property = {
        'Fin_sqft': 2500,
        'District': 'District 3',
        'Lotsize': 8000,
        'Property_Age': 15,
        'Total_Bathrooms': 3.5,
        'Sale_Year': 2024
    }
    
    try:
        # Test Random Forest prediction
        rf_prediction = predict_with_saved_model(sample_property, 'random_forest')
        print(f"✅ Random Forest prediction: ${rf_prediction:,.0f}")
        
        # Test Linear Regression prediction
        lr_prediction = predict_with_saved_model(sample_property, 'linear_regression')
        print(f"✅ Linear Regression prediction: ${lr_prediction:,.0f}")
        
        print("✅ Model persistence test successful!")
        return True
        
    except Exception as e:
        print(f"❌ Model persistence test failed: {e}")
        return False

if __name__ == "__main__":
    print("🏠 MODEL PERSISTENCE SCRIPT")
    print("=" * 50)
    
    # Save models
    if save_models():
        print("\n📦 Models saved successfully!")
        
        # Test loading
        if test_model_persistence():
            print("\n🎉 Model persistence complete!")
            print("\n📁 Saved files:")
            print("├── results/random_forest_model.pkl")
            print("├── results/linear_regression_model.pkl")
            print("├── results/feature_names.pkl")
            print("├── results/data_stats.pkl")
            print("└── results/complete_model_package.pkl")
        else:
            print("\n❌ Model testing failed!")
    else:
        print("\n❌ Model saving failed!") 