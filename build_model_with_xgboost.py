#!/usr/bin/env python3
"""
Enhanced Machine Learning Model Building with XGBoost
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

print("=== ENHANCED MACHINE LEARNING MODEL BUILDING WITH XGBOOST ===")

# Step 1: Load and prepare data
print("\n1. Loading cleaned data...")
df = pd.read_csv("residential_cleaned_v2.csv")
print(f"Dataset shape: {df.shape}")

# Step 2: Feature selection based on EDA findings
print("\n2. Feature selection...")
selected_features = [
    'Fin_sqft',           # Strongest correlation (0.544)
    'Total_Bathrooms',    # Strong correlation (0.487)
    'Lotsize',           # Moderate correlation (0.215)
    'District',          # Geographic location
    'Property_Age',      # Property age
    'Sale_Year'          # Temporal factor
]

print(f"Selected features: {selected_features}")

# Step 3: Prepare features and target
print("\n3. Preparing features and target...")
X = df[selected_features].copy()
y = df['Sale_price']

# Handle categorical variables
le_district = LabelEncoder()
X['District'] = le_district.fit_transform(X['District'])

print(f"Feature matrix shape: {X.shape}")
print(f"Target shape: {y.shape}")

# Step 4: Split data into training and testing sets
print("\n4. Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Training set: {X_train.shape[0]} samples")
print(f"Testing set: {X_test.shape[0]} samples")

# Step 5: Scale features
print("\n5. Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 6: Train models
print("\n6. Training models...")

# Model 1: Linear Regression
print("Training Linear Regression...")
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)

# Model 2: Random Forest
print("Training Random Forest...")
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train_scaled, y_train)

# Model 3: XGBoost
print("Training XGBoost...")
xgb_model = xgb.XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6,
    random_state=42
)
xgb_model.fit(X_train_scaled, y_train)

# Step 7: Make predictions
print("\n7. Making predictions...")
lr_pred = lr_model.predict(X_test_scaled)
rf_pred = rf_model.predict(X_test_scaled)
xgb_pred = xgb_model.predict(X_test_scaled)

# Step 8: Evaluate models
print("\n8. Model evaluation...")

def evaluate_model(y_true, y_pred, model_name):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    print(f"\n{model_name} Results:")
    print(f"R² Score: {r2:.4f}")
    print(f"RMSE: ${rmse:,.0f}")
    print(f"MAE: ${mae:,.0f}")
    print(f"Mean Absolute Percentage Error: {np.mean(np.abs((y_true - y_pred) / y_true)) * 100:.2f}%")
    
    return {'r2': r2, 'rmse': rmse, 'mae': mae}

# Evaluate all models
lr_metrics = evaluate_model(y_test, lr_pred, "Linear Regression")
rf_metrics = evaluate_model(y_test, rf_pred, "Random Forest")
xgb_metrics = evaluate_model(y_test, xgb_pred, "XGBoost")

# Step 9: Feature importance comparison
print("\n9. Feature importance analysis...")

# Random Forest feature importance
rf_importance = pd.DataFrame({
    'feature': selected_features,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

# XGBoost feature importance
xgb_importance = pd.DataFrame({
    'feature': selected_features,
    'importance': xgb_model.feature_importances_
}).sort_values('importance', ascending=False)

print("Feature importance (Random Forest):")
for idx, row in rf_importance.iterrows():
    print(f"{row['feature']}: {row['importance']:.4f}")

print("\nFeature importance (XGBoost):")
for idx, row in xgb_importance.iterrows():
    print(f"{row['feature']}: {row['importance']:.4f}")

# Step 10: Create enhanced visualizations
print("\n10. Creating enhanced visualizations...")

plt.figure(figsize=(20, 15))

# Actual vs Predicted plots
plt.subplot(3, 4, 1)
plt.scatter(y_test, lr_pred, alpha=0.5, s=1)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title('Linear Regression: Actual vs Predicted')

plt.subplot(3, 4, 2)
plt.scatter(y_test, rf_pred, alpha=0.5, s=1)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title('Random Forest: Actual vs Predicted')

plt.subplot(3, 4, 3)
plt.scatter(y_test, xgb_pred, alpha=0.5, s=1)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title('XGBoost: Actual vs Predicted')

# Residual plots
plt.subplot(3, 4, 4)
lr_residuals = y_test - lr_pred
plt.scatter(lr_pred, lr_residuals, alpha=0.5, s=1)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Predicted Price')
plt.ylabel('Residuals')
plt.title('Linear Regression: Residuals')

plt.subplot(3, 4, 5)
rf_residuals = y_test - rf_pred
plt.scatter(rf_pred, rf_residuals, alpha=0.5, s=1)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Predicted Price')
plt.ylabel('Residuals')
plt.title('Random Forest: Residuals')

plt.subplot(3, 4, 6)
xgb_residuals = y_test - xgb_pred
plt.scatter(xgb_pred, xgb_residuals, alpha=0.5, s=1)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Predicted Price')
plt.ylabel('Residuals')
plt.title('XGBoost: Residuals')

# Feature importance comparison
plt.subplot(3, 4, 7)
plt.barh(range(len(rf_importance)), rf_importance['importance'])
plt.yticks(range(len(rf_importance)), rf_importance['feature'])
plt.xlabel('Importance')
plt.title('Feature Importance (Random Forest)')

plt.subplot(3, 4, 8)
plt.barh(range(len(xgb_importance)), xgb_importance['importance'])
plt.yticks(range(len(xgb_importance)), xgb_importance['feature'])
plt.xlabel('Importance')
plt.title('Feature Importance (XGBoost)')

# Model comparison
plt.subplot(3, 4, 9)
models = ['Linear Regression', 'Random Forest', 'XGBoost']
r2_scores = [lr_metrics['r2'], rf_metrics['r2'], xgb_metrics['r2']]
colors = ['skyblue', 'lightgreen', 'orange']
bars = plt.bar(models, r2_scores, color=colors)
plt.ylabel('R² Score')
plt.title('Model Performance Comparison (R²)')
plt.ylim(0, 1)

# Add value labels on bars
for bar, score in zip(bars, r2_scores):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
             f'{score:.3f}', ha='center', va='bottom')

# RMSE comparison
plt.subplot(3, 4, 10)
rmse_scores = [lr_metrics['rmse'], rf_metrics['rmse'], xgb_metrics['rmse']]
bars = plt.bar(models, rmse_scores, color=colors)
plt.ylabel('RMSE ($)')
plt.title('Model Performance Comparison (RMSE)')

# Add value labels on bars
for bar, score in zip(bars, rmse_scores):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1000, 
             f'${score:,.0f}', ha='center', va='bottom')

# MAE comparison
plt.subplot(3, 4, 11)
mae_scores = [lr_metrics['mae'], rf_metrics['mae'], xgb_metrics['mae']]
bars = plt.bar(models, mae_scores, color=colors)
plt.ylabel('MAE ($)')
plt.title('Model Performance Comparison (MAE)')

# Add value labels on bars
for bar, score in zip(bars, mae_scores):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1000, 
             f'${score:,.0f}', ha='center', va='bottom')

# Feature importance comparison
plt.subplot(3, 4, 12)
x = np.arange(len(selected_features))
width = 0.35

plt.bar(x - width/2, rf_importance['importance'], width, label='Random Forest', alpha=0.8)
plt.bar(x + width/2, xgb_importance['importance'], width, label='XGBoost', alpha=0.8)

plt.xlabel('Features')
plt.ylabel('Importance')
plt.title('Feature Importance Comparison')
plt.xticks(x, selected_features, rotation=45, ha='right')
plt.legend()
plt.tight_layout()

plt.savefig('enhanced_model_results.png', dpi=300, bbox_inches='tight')
print("Enhanced model results saved as: enhanced_model_results.png")

# Step 11: Save enhanced model summary
print("\n11. Saving enhanced model summary...")
with open('enhanced_model_summary.txt', 'w') as f:
    f.write("ENHANCED MACHINE LEARNING MODEL SUMMARY\n")
    f.write("========================================\n\n")
    
    f.write("Dataset Information:\n")
    f.write(f"Total properties: {len(df):,}\n")
    f.write(f"Training samples: {len(X_train):,}\n")
    f.write(f"Testing samples: {len(X_test):,}\n\n")
    
    f.write("Selected Features:\n")
    for feature in selected_features:
        f.write(f"- {feature}\n")
    f.write("\n")
    
    f.write("Model Performance:\n")
    f.write(f"Linear Regression R²: {lr_metrics['r2']:.4f}\n")
    f.write(f"Linear Regression RMSE: ${lr_metrics['rmse']:,.0f}\n")
    f.write(f"Random Forest R²: {rf_metrics['r2']:.4f}\n")
    f.write(f"Random Forest RMSE: ${rf_metrics['rmse']:,.0f}\n")
    f.write(f"XGBoost R²: {xgb_metrics['r2']:.4f}\n")
    f.write(f"XGBoost RMSE: ${xgb_metrics['rmse']:,.0f}\n\n")
    
    f.write("Best Model: ")
    best_model = max([('Linear Regression', lr_metrics['r2']), 
                     ('Random Forest', rf_metrics['r2']), 
                     ('XGBoost', xgb_metrics['r2'])], key=lambda x: x[1])
    f.write(f"{best_model[0]} with R² = {best_model[1]:.4f}\n\n")
    
    f.write("Feature Importance (Random Forest):\n")
    for idx, row in rf_importance.iterrows():
        f.write(f"{row['feature']}: {row['importance']:.4f}\n")
    
    f.write("\nFeature Importance (XGBoost):\n")
    for idx, row in xgb_importance.iterrows():
        f.write(f"{row['feature']}: {row['importance']:.4f}\n")

print("Enhanced model summary saved as: enhanced_model_summary.txt")
print("\nEnhanced model building completed successfully!") 