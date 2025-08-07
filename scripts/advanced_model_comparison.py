#!/usr/bin/env python3
"""
Advanced Model Comparison with Hyperparameter Tuning
Demonstrates graduate-level machine learning techniques
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

from scripts.data_cleaning_v2 import load_and_clean_data

def create_advanced_models():
    """Create a comprehensive set of models for comparison"""
    
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(),
        'Lasso Regression': Lasso(),
        'Elastic Net': ElasticNet(),
        'Random Forest': RandomForestRegressor(random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(random_state=42),
        'Support Vector Regression': SVR(),
        'Neural Network': MLPRegressor(random_state=42, max_iter=1000)
    }
    
    return models

def define_hyperparameter_grids():
    """Define hyperparameter grids for each model"""
    
    param_grids = {
        'Ridge Regression': {
            'alpha': [0.001, 0.01, 0.1, 1, 10, 100]
        },
        'Lasso Regression': {
            'alpha': [0.001, 0.01, 0.1, 1, 10, 100]
        },
        'Elastic Net': {
            'alpha': [0.001, 0.01, 0.1, 1, 10],
            'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9]
        },
        'Random Forest': {
            'n_estimators': [50, 100, 200],
            'max_depth': [10, 20, 30, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        },
        'Gradient Boosting': {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.1, 0.2],
            'max_depth': [3, 5, 7],
            'subsample': [0.8, 0.9, 1.0]
        },
        'Support Vector Regression': {
            'C': [0.1, 1, 10, 100],
            'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
            'kernel': ['rbf', 'linear']
        },
        'Neural Network': {
            'hidden_layer_sizes': [(50,), (100,), (50, 25), (100, 50)],
            'alpha': [0.0001, 0.001, 0.01],
            'learning_rate_init': [0.001, 0.01, 0.1]
        }
    }
    
    return param_grids

def perform_hyperparameter_tuning(X, y, models, param_grids):
    """Perform hyperparameter tuning for each model"""
    
    print("🔍 Performing hyperparameter tuning...")
    tuned_models = {}
    best_scores = {}
    
    for name, model in models.items():
        if name in param_grids:
            print(f"\n🎯 Tuning {name}...")
            
            # Use GridSearchCV for hyperparameter tuning
            grid_search = GridSearchCV(
                model, 
                param_grids[name], 
                cv=5, 
                scoring='r2',
                n_jobs=-1,
                verbose=0
            )
            
            grid_search.fit(X, y)
            
            tuned_models[name] = grid_search.best_estimator_
            best_scores[name] = grid_search.best_score_
            
            print(f"✅ {name} - Best R²: {grid_search.best_score_:.4f}")
            print(f"   Best params: {grid_search.best_params_}")
        else:
            # For models without hyperparameters (like Linear Regression)
            tuned_models[name] = model
            scores = cross_val_score(model, X, y, cv=5, scoring='r2')
            best_scores[name] = scores.mean()
            print(f"✅ {name} - R²: {scores.mean():.4f} ± {scores.std():.4f}")
    
    return tuned_models, best_scores

def create_ensemble_model(tuned_models, X, y):
    """Create an ensemble model combining the best models"""
    
    print("\n🤝 Creating ensemble model...")
    
    # Select top 3 models for ensemble
    best_models = []
    for name, model in tuned_models.items():
        if hasattr(model, 'predict'):
            best_models.append((name, model))
    
    # Create voting regressor
    estimators = [(name, model) for name, model in best_models[:3]]
    ensemble = VotingRegressor(estimators=estimators)
    
    # Train ensemble
    ensemble.fit(X, y)
    ensemble_score = cross_val_score(ensemble, X, y, cv=5, scoring='r2').mean()
    
    print(f"✅ Ensemble model - R²: {ensemble_score:.4f}")
    
    return ensemble, ensemble_score

def comprehensive_evaluation(X, y, models, ensemble):
    """Perform comprehensive model evaluation"""
    
    print("\n📊 Performing comprehensive evaluation...")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    results = {}
    
    for name, model in models.items():
        print(f"\n📈 Evaluating {name}...")
        
        # Train model
        if name in ['Support Vector Regression', 'Neural Network']:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
        
        # Calculate metrics
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        
        results[name] = {
            'R²': r2,
            'RMSE': rmse,
            'MAE': mae,
            'RMSE_%': (rmse / y_test.mean()) * 100
        }
        
        print(f"   R²: {r2:.4f}")
        print(f"   RMSE: ${rmse:,.0f}")
        print(f"   MAE: ${mae:,.0f}")
    
    # Evaluate ensemble
    if ensemble:
        print(f"\n📈 Evaluating Ensemble Model...")
        ensemble.fit(X_train, y_train)
        y_pred_ensemble = ensemble.predict(X_test)
        
        r2_ensemble = r2_score(y_test, y_pred_ensemble)
        rmse_ensemble = np.sqrt(mean_squared_error(y_test, y_pred_ensemble))
        mae_ensemble = mean_absolute_error(y_test, y_pred_ensemble)
        
        results['Ensemble'] = {
            'R²': r2_ensemble,
            'RMSE': rmse_ensemble,
            'MAE': mae_ensemble,
            'RMSE_%': (rmse_ensemble / y_test.mean()) * 100
        }
        
        print(f"   R²: {r2_ensemble:.4f}")
        print(f"   RMSE: ${rmse_ensemble:,.0f}")
        print(f"   MAE: ${mae_ensemble:,.0f}")
    
    return results

def create_advanced_visualizations(results, X, y):
    """Create advanced visualizations for model comparison"""
    
    print("\n🎨 Creating advanced visualizations...")
    
    # Create results DataFrame
    results_df = pd.DataFrame(results).T
    
    # Create comprehensive comparison plot
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Advanced Model Comparison Analysis', fontsize=16, fontweight='bold')
    
    # 1. R² Score Comparison
    ax1 = axes[0, 0]
    results_df['R²'].sort_values(ascending=True).plot(kind='barh', ax=ax1, color='skyblue')
    ax1.set_title('Model Performance (R² Score)')
    ax1.set_xlabel('R² Score')
    ax1.grid(True, alpha=0.3)
    
    # 2. RMSE Comparison
    ax2 = axes[0, 1]
    results_df['RMSE'].sort_values(ascending=False).plot(kind='barh', ax=ax2, color='lightcoral')
    ax2.set_title('Model Error (RMSE)')
    ax2.set_xlabel('RMSE ($)')
    ax2.grid(True, alpha=0.3)
    
    # 3. RMSE as Percentage of Mean Price
    ax3 = axes[1, 0]
    results_df['RMSE_%'].sort_values(ascending=True).plot(kind='barh', ax=ax3, color='lightgreen')
    ax3.set_title('RMSE as % of Mean Price')
    ax3.set_xlabel('RMSE (%)')
    ax3.grid(True, alpha=0.3)
    
    # 4. Model Ranking (Combined Score)
    ax4 = axes[1, 1]
    # Create combined score (normalized R² - normalized RMSE)
    combined_score = (results_df['R²'] - results_df['RMSE_%'] / 100).sort_values(ascending=True)
    combined_score.plot(kind='barh', ax=ax4, color='gold')
    ax4.set_title('Combined Performance Score')
    ax4.set_xlabel('Score')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('visualizations/advanced_model_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return results_df

def save_advanced_results(results_df, tuned_models, ensemble):
    """Save advanced analysis results"""
    
    print("\n💾 Saving advanced results...")
    
    # Save results to CSV
    results_df.to_csv('data/advanced_model_results.csv')
    print("✅ Advanced model results saved to data/advanced_model_results.csv")
    
    # Save detailed report
    report_path = Path("reports") / "advanced_model_analysis.txt"
    
    with open(report_path, 'w') as f:
        f.write("ADVANCED MODEL COMPARISON ANALYSIS\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("EXECUTIVE SUMMARY\n")
        f.write("-" * 20 + "\n")
        f.write(f"Best Model: {results_df['R²'].idxmax()}\n")
        f.write(f"Best R² Score: {results_df['R²'].max():.4f}\n")
        f.write(f"Lowest RMSE: ${results_df['RMSE'].min():,.0f}\n")
        f.write(f"Ensemble Performance: {results_df.loc['Ensemble', 'R²']:.4f}\n\n")
        
        f.write("DETAILED RESULTS\n")
        f.write("-" * 20 + "\n")
        f.write(results_df.to_string())
        f.write("\n\n")
        
        f.write("RECOMMENDATIONS\n")
        f.write("-" * 20 + "\n")
        f.write("1. Use ensemble model for production deployment\n")
        f.write("2. Consider feature engineering for further improvement\n")
        f.write("3. Regular model retraining with new data\n")
        f.write("4. Monitor model performance in production\n")
    
    print("✅ Advanced analysis report saved to reports/advanced_model_analysis.txt")

def main():
    """Main execution function"""
    print("🏠 ADVANCED MODEL COMPARISON")
    print("=" * 50)
    print("Graduate-Level Machine Learning Analysis")
    print("=" * 50)
    
    # Load data
    print("📊 Loading and preparing data...")
    data = load_and_clean_data()
    X = data.drop('Sale_Price', axis=1)
    y = data['Sale_Price']
    
    print(f"Dataset shape: {X.shape}")
    print(f"Features: {list(X.columns)}")
    
    # Create models
    models = create_advanced_models()
    param_grids = define_hyperparameter_grids()
    
    # Perform hyperparameter tuning
    tuned_models, best_scores = perform_hyperparameter_tuning(X, y, models, param_grids)
    
    # Create ensemble
    ensemble, ensemble_score = create_ensemble_model(tuned_models, X, y)
    
    # Comprehensive evaluation
    results = comprehensive_evaluation(X, y, tuned_models, ensemble)
    
    # Create visualizations
    results_df = create_advanced_visualizations(results, X, y)
    
    # Save results
    save_advanced_results(results_df, tuned_models, ensemble)
    
    print("\n🎉 Advanced model comparison complete!")
    print("\n📊 Key Findings:")
    print(f"├── Best Individual Model: {results_df['R²'].idxmax()}")
    print(f"├── Best R² Score: {results_df['R²'].max():.4f}")
    print(f"├── Ensemble Performance: {results_df.loc['Ensemble', 'R²']:.4f}")
    print(f"└── Models Analyzed: {len(results_df)}")

if __name__ == "__main__":
    main() 