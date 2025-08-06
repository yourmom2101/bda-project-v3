#!/usr/bin/env python3
"""
Best Feature Engineering for House Price Prediction
Implementing the 5 most impactful techniques
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

print("=== SIMPLE MODEL ANALYSIS FOR HOUSE PRICE PREDICTION ===")

# Load data
df = pd.read_csv("residential_cleaned_v2.csv")
print(f"Original dataset shape: {df.shape}")

# Original features
original_features = ['Fin_sqft', 'Total_Bathrooms', 'Lotsize', 'District', 'Property_Age', 'Sale_Year']

print("\n1. Using original features only...")

# Use only original features
final_features = original_features

print(f"\nFinal feature set ({len(final_features)} features):")
for i, feature in enumerate(final_features, 1):
    print(f"   {i:2d}. {feature}")

# Prepare data
print("\n2. Preparing data...")

# Handle missing values
df_clean = df[final_features + ['Sale_price']].dropna()

# Encode categorical variables
le_district = LabelEncoder()
df_clean['District'] = le_district.fit_transform(df_clean['District'])

# Prepare X and y
X = df_clean[final_features]
y = df_clean['Sale_price']

print(f"Clean dataset shape: {X.shape}")

# Split data
print("\n3. Splitting and scaling data...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Testing set: {X_test.shape[0]} samples")

# Train models
print("\n4. Training models...")

# Original model (for comparison)
print("   Training original model...")
original_features_clean = [f for f in original_features if f in X.columns]
X_train_orig = X_train[original_features_clean]
X_test_orig = X_test[original_features_clean]

scaler_orig = StandardScaler()
X_train_orig_scaled = scaler_orig.fit_transform(X_train_orig)
X_test_orig_scaled = scaler_orig.transform(X_test_orig)

# Train original models
rf_original = RandomForestRegressor(n_estimators=100, random_state=42)
lr_original = LinearRegression()

rf_original.fit(X_train_orig_scaled, y_train)
lr_original.fit(X_train_orig_scaled, y_train)

# Enhanced model
print("   Training enhanced model...")
rf_enhanced = RandomForestRegressor(n_estimators=100, random_state=42)
lr_enhanced = LinearRegression()

rf_enhanced.fit(X_train_scaled, y_train)
lr_enhanced.fit(X_train_scaled, y_train)

# Evaluate models
print("\n5. Evaluating models...")

# Original model predictions
rf_orig_pred = rf_original.predict(X_test_orig_scaled)
lr_orig_pred = lr_original.predict(X_test_orig_scaled)

rf_orig_r2 = r2_score(y_test, rf_orig_pred)
lr_orig_r2 = r2_score(y_test, lr_orig_pred)

rf_orig_rmse = np.sqrt(mean_squared_error(y_test, rf_orig_pred))
lr_orig_rmse = np.sqrt(mean_squared_error(y_test, lr_orig_pred))

rf_orig_mae = mean_absolute_error(y_test, rf_orig_pred)
lr_orig_mae = mean_absolute_error(y_test, lr_orig_pred)

# Enhanced model predictions
rf_enhanced_pred = rf_enhanced.predict(X_test_scaled)
lr_enhanced_pred = lr_enhanced.predict(X_test_scaled)

rf_enhanced_r2 = r2_score(y_test, rf_enhanced_pred)
lr_enhanced_r2 = r2_score(y_test, lr_enhanced_pred)

rf_enhanced_rmse = np.sqrt(mean_squared_error(y_test, rf_enhanced_pred))
lr_enhanced_rmse = np.sqrt(mean_squared_error(y_test, lr_enhanced_pred))

rf_enhanced_mae = mean_absolute_error(y_test, rf_enhanced_pred)
lr_enhanced_mae = mean_absolute_error(y_test, lr_enhanced_pred)

print(f"\nModel Performance Comparison:")
print(f"{'Model':<15} {'Original R²':<12} {'Enhanced R²':<12} {'Improvement':<12}")
print("-" * 55)
print(f"{'Random Forest':<15} {rf_orig_r2:<12.4f} {rf_enhanced_r2:<12.4f} {rf_enhanced_r2-rf_orig_r2:<+12.4f}")
print(f"{'Linear Reg.':<15} {lr_orig_r2:<12.4f} {lr_enhanced_r2:<12.4f} {lr_enhanced_r2-lr_orig_r2:<+12.4f}")

print(f"\nRMSE Comparison:")
print(f"{'Model':<15} {'Original RMSE':<15} {'Enhanced RMSE':<15} {'Improvement':<12}")
print("-" * 60)
print(f"{'Random Forest':<15} ${rf_orig_rmse:<14,.0f} ${rf_enhanced_rmse:<14,.0f} {rf_enhanced_rmse-rf_orig_rmse:<+12,.0f}")
print(f"{'Linear Reg.':<15} ${lr_orig_rmse:<14,.0f} ${lr_enhanced_rmse:<14,.0f} {lr_enhanced_rmse-lr_orig_rmse:<+12,.0f}")

# Feature importance analysis
print("\n6. Analyzing feature importance...")

# Enhanced model feature importance (Random Forest)
importance_df = pd.DataFrame({
    'feature': final_features,
    'importance': rf_enhanced.feature_importances_
}).sort_values('importance', ascending=False)

print(f"\nTop 10 Most Important Features (Enhanced Random Forest):")
for idx, row in importance_df.head(10).iterrows():
    print(f"   {row['feature']:<25}: {row['importance']:.4f}")

# Compare with original features
print(f"\nOriginal Features Importance:")
for feature in original_features:
    if feature in importance_df['feature'].values:
        importance = importance_df[importance_df['feature'] == feature]['importance'].iloc[0]
        print(f"   {feature:<25}: {importance:.4f}")

print(f"\nAll Features Importance:")
for feature in final_features:
    if feature in importance_df['feature'].values:
        importance = importance_df[importance_df['feature'] == feature]['importance'].iloc[0]
        print(f"   {feature:<25}: {importance:.4f}")

# Create visualizations
print("\n7. Creating visualizations...")

plt.figure(figsize=(15, 10))

# Model comparison
plt.subplot(2, 3, 1)
models = ['Random Forest', 'Linear Regression']
r2_scores = [rf_enhanced_r2, lr_enhanced_r2]
colors = ['lightgreen', 'lightblue']
bars = plt.bar(models, r2_scores, color=colors)
plt.ylabel('R² Score')
plt.title('Model Performance Comparison')
plt.ylim(0, 1)

# Add value labels on bars
for bar, score in zip(bars, r2_scores):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
             f'{score:.3f}', ha='center', va='bottom')

# RMSE comparison
plt.subplot(2, 3, 2)
rmse_scores = [rf_enhanced_rmse, lr_enhanced_rmse]
bars = plt.bar(models, rmse_scores, color=colors)
plt.ylabel('RMSE ($)')
plt.title('RMSE Comparison')

# Add value labels on bars
for bar, score in zip(bars, rmse_scores):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1000, 
             f'${score:,.0f}', ha='center', va='bottom')

# Feature importance
plt.subplot(2, 3, 3)
top_features = importance_df.head(8)
plt.barh(range(len(top_features)), top_features['importance'])
plt.yticks(range(len(top_features)), top_features['feature'])
plt.xlabel('Importance')
plt.title('Top 8 Feature Importance')

# Actual vs Predicted (Random Forest)
plt.subplot(2, 3, 4)
plt.scatter(y_test, rf_enhanced_pred, alpha=0.5, s=1)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title('Random Forest: Actual vs Predicted')

# Actual vs Predicted (Linear Regression)
plt.subplot(2, 3, 5)
plt.scatter(y_test, lr_enhanced_pred, alpha=0.5, s=1)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title('Linear Regression: Actual vs Predicted')

# Residuals comparison
plt.subplot(2, 3, 6)
rf_residuals = y_test - rf_enhanced_pred
lr_residuals = y_test - lr_enhanced_pred
plt.scatter(rf_enhanced_pred, rf_residuals, alpha=0.5, s=1, label='Random Forest', color='lightgreen')
plt.scatter(lr_enhanced_pred, lr_residuals, alpha=0.5, s=1, label='Linear Regression', color='lightblue')
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Predicted Price')
plt.ylabel('Residuals')
plt.title('Residuals Comparison')
plt.legend()

plt.tight_layout()
plt.savefig('simple_model_results.png', dpi=300, bbox_inches='tight')

# Save results
print("\n8. Saving results...")

# Save dataset
df_clean.to_csv('residential_simple.csv', index=False)

# Save feature importance
importance_df.to_csv('simple_feature_importance.csv', index=False)

# Save model summary
with open('simple_model_summary.txt', 'w') as f:
    f.write("SIMPLE MODEL SUMMARY\n")
    f.write("===================\n\n")
    
    f.write("Features Used:\n")
    for feature in final_features:
        f.write(f"- {feature}\n")
    f.write("\n")
    
    f.write("Model Performance:\n")
    f.write(f"Random Forest R²: {rf_enhanced_r2:.4f}\n")
    f.write(f"Random Forest RMSE: ${rf_enhanced_rmse:,.0f}\n")
    f.write(f"Linear Regression R²: {lr_enhanced_r2:.4f}\n")
    f.write(f"Linear Regression RMSE: ${lr_enhanced_rmse:,.0f}\n\n")
    
    f.write("Best Model: ")
    if rf_enhanced_r2 > lr_enhanced_r2:
        f.write(f"Random Forest with R² = {rf_enhanced_r2:.4f}\n\n")
    else:
        f.write(f"Linear Regression with R² = {lr_enhanced_r2:.4f}\n\n")
    
    f.write("Top 5 Most Important Features (Random Forest):\n")
    for idx, row in importance_df.head(5).iterrows():
        f.write(f"{row['feature']}: {row['importance']:.4f}\n")

print("\nSimple model analysis completed successfully!")
print(f"Dataset saved as: residential_simple.csv")
print(f"Feature importance saved as: simple_feature_importance.csv")
print(f"Results visualization saved as: simple_model_results.png")
print(f"Summary saved as: simple_model_summary.txt") 