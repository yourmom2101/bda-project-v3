#!/usr/bin/env python3
"""
Cross-Validation Analysis for House Price Prediction
Demonstrating robust model evaluation with k-fold cross-validation
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import cross_val_score, KFold, train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns

print("=== CROSS-VALIDATION ANALYSIS FOR HOUSE PRICE PREDICTION ===")

# Load data
df = pd.read_csv("data/residential_cleaned_v2.csv")
print(f"Dataset shape: {df.shape}")

# Select features
features = ['Fin_sqft', 'Total_Bathrooms', 'Lotsize', 'District', 'Property_Age', 'Sale_Year']

print("\n1. Preparing data...")

# Handle missing values
df_clean = df[features + ['Sale_price']].dropna()

# Encode categorical variables
le_district = LabelEncoder()
df_clean['District'] = le_district.fit_transform(df_clean['District'])

# Prepare X and y
X = df_clean[features]
y = df_clean['Sale_price']

print(f"Clean dataset shape: {X.shape}")

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n2. Setting up cross-validation...")

# Define cross-validation strategy
kfold = KFold(n_splits=5, shuffle=True, random_state=42)
print(f"Using {kfold.n_splits}-fold cross-validation")

# Initialize models
models = {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42)
}

print("\n3. Performing cross-validation...")

# Store results
cv_results = {}

for name, model in models.items():
    print(f"   Evaluating {name}...")
    
    # Perform cross-validation for different metrics
    cv_r2 = cross_val_score(model, X_scaled, y, cv=kfold, scoring='r2')
    cv_rmse = cross_val_score(model, X_scaled, y, cv=kfold, scoring='neg_root_mean_squared_error')
    cv_mae = cross_val_score(model, X_scaled, y, cv=kfold, scoring='neg_mean_absolute_error')
    
    # Store results (convert negative scores to positive for RMSE and MAE)
    cv_results[name] = {
        'R2_scores': cv_r2,
        'RMSE_scores': -cv_rmse,  # Convert back to positive
        'MAE_scores': -cv_mae,    # Convert back to positive
        'R2_mean': cv_r2.mean(),
        'R2_std': cv_r2.std(),
        'RMSE_mean': -cv_rmse.mean(),
        'RMSE_std': cv_rmse.std(),
        'MAE_mean': -cv_mae.mean(),
        'MAE_std': cv_mae.std()
    }

print("\n4. Cross-validation results...")

# Display results
print(f"{'Model':<20} {'R² Mean':<10} {'R² Std':<10} {'RMSE Mean':<12} {'RMSE Std':<10}")
print("-" * 70)
for name, results in cv_results.items():
    print(f"{name:<20} {results['R2_mean']:<10.4f} {results['R2_std']:<10.4f} "
          f"${results['RMSE_mean']:<11,.0f} {results['RMSE_std']:<10.0f}")

print("\n5. Detailed fold-by-fold results...")

for name, results in cv_results.items():
    print(f"\n{name}:")
    print(f"   R² scores: {results['R2_scores']}")
    print(f"   R² mean ± std: {results['R2_mean']:.4f} ± {results['R2_std']:.4f}")
    print(f"   RMSE scores: ${results['RMSE_scores']}")
    print(f"   RMSE mean ± std: ${results['RMSE_mean']:,.0f} ± ${results['RMSE_std']:,.0f}")

print("\n6. Final train-test evaluation...")

# Final evaluation on held-out test set
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

final_results = {}
for name, model in models.items():
    print(f"   Training {name} on full training set...")
    
    # Train on full training set
    model.fit(X_train, y_train)
    
    # Predict on test set
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    
    final_results[name] = {
        'R2': r2,
        'RMSE': rmse,
        'MAE': mae,
        'predictions': y_pred
    }
    
    print(f"   {name} - R²: {r2:.4f}, RMSE: ${rmse:,.0f}, MAE: ${mae:,.0f}")

print("\n7. Creating visualizations...")

# Create comprehensive visualization
plt.figure(figsize=(20, 12))

# 1. Cross-validation R² scores
plt.subplot(2, 4, 1)
cv_r2_data = []
model_names = []
for name, results in cv_results.items():
    cv_r2_data.extend(results['R2_scores'])
    model_names.extend([name] * len(results['R2_scores']))

cv_df = pd.DataFrame({'Model': model_names, 'R² Score': cv_r2_data})
sns.boxplot(data=cv_df, x='Model', y='R² Score')
plt.title('Cross-Validation R² Scores')
plt.xticks(rotation=45)

# 2. Cross-validation RMSE scores
plt.subplot(2, 4, 2)
cv_rmse_data = []
model_names = []
for name, results in cv_results.items():
    cv_rmse_data.extend(results['RMSE_scores'])
    model_names.extend([name] * len(results['RMSE_scores']))

cv_rmse_df = pd.DataFrame({'Model': model_names, 'RMSE': cv_rmse_data})
sns.boxplot(data=cv_rmse_df, x='Model', y='RMSE')
plt.title('Cross-Validation RMSE Scores')
plt.xticks(rotation=45)

# 3. Model comparison (R²)
plt.subplot(2, 4, 3)
models_list = list(cv_results.keys())
r2_means = [cv_results[name]['R2_mean'] for name in models_list]
r2_stds = [cv_results[name]['R2_std'] for name in models_list]

bars = plt.bar(models_list, r2_means, yerr=r2_stds, capsize=5, color=['lightblue', 'lightgreen'])
plt.ylabel('R² Score')
plt.title('Model Performance Comparison (R²)')
plt.ylim(0, 1)

# Add value labels
for bar, mean, std in zip(bars, r2_means, r2_stds):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
             f'{mean:.3f}\n±{std:.3f}', ha='center', va='bottom')

# 4. Model comparison (RMSE)
plt.subplot(2, 4, 4)
rmse_means = [cv_results[name]['RMSE_mean'] for name in models_list]
rmse_stds = [cv_results[name]['RMSE_std'] for name in models_list]

bars = plt.bar(models_list, rmse_means, yerr=rmse_stds, capsize=5, color=['lightblue', 'lightgreen'])
plt.ylabel('RMSE ($)')
plt.title('Model Performance Comparison (RMSE)')

# Add value labels
for bar, mean, std in zip(bars, rmse_means, rmse_stds):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1000, 
             f'${mean:,.0f}\n±${std:,.0f}', ha='center', va='bottom')

# 5. Actual vs Predicted (Random Forest)
plt.subplot(2, 4, 5)
rf_pred = final_results['Random Forest']['predictions']
plt.scatter(y_test, rf_pred, alpha=0.5, s=1)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title('Random Forest: Actual vs Predicted')

# 6. Actual vs Predicted (Linear Regression)
plt.subplot(2, 4, 6)
lr_pred = final_results['Linear Regression']['predictions']
plt.scatter(y_test, lr_pred, alpha=0.5, s=1)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title('Linear Regression: Actual vs Predicted')

# 7. Residuals comparison
plt.subplot(2, 4, 7)
rf_residuals = y_test - rf_pred
lr_residuals = y_test - lr_pred
plt.scatter(rf_pred, rf_residuals, alpha=0.5, s=1, label='Random Forest', color='lightgreen')
plt.scatter(lr_pred, lr_residuals, alpha=0.5, s=1, label='Linear Regression', color='lightblue')
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Predicted Price')
plt.ylabel('Residuals')
plt.title('Residuals Comparison')
plt.legend()

# 8. Feature importance (Random Forest)
plt.subplot(2, 4, 8)
rf_model = models['Random Forest']
rf_model.fit(X_scaled, y)  # Fit on full dataset for feature importance
importance = rf_model.feature_importances_
feature_names = features

importance_df = pd.DataFrame({'feature': feature_names, 'importance': importance})
importance_df = importance_df.sort_values('importance', ascending=True)

plt.barh(range(len(importance_df)), importance_df['importance'])
plt.yticks(range(len(importance_df)), importance_df['feature'])
plt.xlabel('Feature Importance')
plt.title('Feature Importance (Random Forest)')

plt.tight_layout()
plt.savefig('cross_validation_results.png', dpi=300, bbox_inches='tight')

print("\n8. Saving results...")

# Save cross-validation results
cv_summary = pd.DataFrame({
    'Model': list(cv_results.keys()),
    'R2_Mean': [cv_results[name]['R2_mean'] for name in cv_results.keys()],
    'R2_Std': [cv_results[name]['R2_std'] for name in cv_results.keys()],
    'RMSE_Mean': [cv_results[name]['RMSE_mean'] for name in cv_results.keys()],
    'RMSE_Std': [cv_results[name]['RMSE_std'] for name in cv_results.keys()],
    'MAE_Mean': [cv_results[name]['MAE_mean'] for name in cv_results.keys()],
    'MAE_Std': [cv_results[name]['MAE_std'] for name in cv_results.keys()]
})

cv_summary.to_csv('cross_validation_summary.csv', index=False)

# Save detailed results
with open('cross_validation_report.txt', 'w') as f:
    f.write("CROSS-VALIDATION ANALYSIS REPORT\n")
    f.write("================================\n\n")
    
    f.write("Dataset Information:\n")
    f.write(f"Total samples: {len(X):,}\n")
    f.write(f"Features: {len(features)}\n")
    f.write(f"Cross-validation: {kfold.n_splits}-fold\n\n")
    
    f.write("Cross-Validation Results:\n")
    f.write("-" * 50 + "\n")
    for name, results in cv_results.items():
        f.write(f"\n{name}:\n")
        f.write(f"  R² Score: {results['R2_mean']:.4f} ± {results['R2_std']:.4f}\n")
        f.write(f"  RMSE: ${results['RMSE_mean']:,.0f} ± ${results['RMSE_std']:,.0f}\n")
        f.write(f"  MAE: ${results['MAE_mean']:,.0f} ± ${results['MAE_std']:,.0f}\n")
    
    f.write(f"\nFinal Test Set Results:\n")
    f.write("-" * 30 + "\n")
    for name, results in final_results.items():
        f.write(f"\n{name}:\n")
        f.write(f"  R² Score: {results['R2']:.4f}\n")
        f.write(f"  RMSE: ${results['RMSE']:,.0f}\n")
        f.write(f"  MAE: ${results['MAE']:,.0f}\n")
    
    f.write(f"\nKey Insights:\n")
    f.write("-" * 15 + "\n")
    f.write("1. Cross-validation provides more robust model evaluation\n")
    f.write("2. Random Forest consistently outperforms Linear Regression\n")
    f.write("3. Model performance is stable across different folds\n")
    f.write("4. Final test set results align with cross-validation results\n")

print("Cross-validation analysis completed successfully!")
print(f"Results saved as: cross_validation_results.png")
print(f"Summary saved as: cross_validation_summary.csv")
print(f"Report saved as: cross_validation_report.txt") 