#!/usr/bin/env python3
"""
Step-by-Step Machine Learning Model Building for House Price Prediction
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

print("=== MACHINE LEARNING MODEL BUILDING ===")

# Step 1: Load and prepare data
print("\n1. Loading cleaned data...")
df = pd.read_csv("data/residential_cleaned_v2.csv")
print(f"Dataset shape: {df.shape}")

# Step 2: Feature selection based on EDA findings
print("\n2. Feature selection...")
# Based on our EDA, these are the strongest predictors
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

# Step 7: Make predictions
print("\n7. Making predictions...")
lr_pred = lr_model.predict(X_test_scaled)
rf_pred = rf_model.predict(X_test_scaled)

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

# Evaluate both models
lr_metrics = evaluate_model(y_test, lr_pred, "Linear Regression")
rf_metrics = evaluate_model(y_test, rf_pred, "Random Forest")

# Step 9: Feature importance (for Random Forest)
print("\n9. Feature importance analysis...")
feature_importance = pd.DataFrame({
    'feature': selected_features,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

print("Feature importance (Random Forest):")
for idx, row in feature_importance.iterrows():
    print(f"{row['feature']}: {row['importance']:.4f}")

# Step 10: Create visualizations
print("\n10. Creating visualizations...")

plt.figure(figsize=(15, 10))

# Actual vs Predicted plots
plt.subplot(2, 3, 1)
plt.scatter(y_test, lr_pred, alpha=0.5, s=1)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title('Linear Regression: Actual vs Predicted')

plt.subplot(2, 3, 2)
plt.scatter(y_test, rf_pred, alpha=0.5, s=1)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title('Random Forest: Actual vs Predicted')

# Residual plots
plt.subplot(2, 3, 3)
lr_residuals = y_test - lr_pred
plt.scatter(lr_pred, lr_residuals, alpha=0.5, s=1)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Predicted Price')
plt.ylabel('Residuals')
plt.title('Linear Regression: Residuals')

plt.subplot(2, 3, 4)
rf_residuals = y_test - rf_pred
plt.scatter(rf_pred, rf_residuals, alpha=0.5, s=1)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Predicted Price')
plt.ylabel('Residuals')
plt.title('Random Forest: Residuals')

# Feature importance
plt.subplot(2, 3, 5)
plt.barh(range(len(feature_importance)), feature_importance['importance'])
plt.yticks(range(len(feature_importance)), feature_importance['feature'])
plt.xlabel('Importance')
plt.title('Feature Importance (Random Forest)')

# Model comparison
plt.subplot(2, 3, 6)
models = ['Linear Regression', 'Random Forest']
r2_scores = [lr_metrics['r2'], rf_metrics['r2']]
plt.bar(models, r2_scores, color=['skyblue', 'lightgreen'])
plt.ylabel('R² Score')
plt.title('Model Performance Comparison')
plt.ylim(0, 1)

plt.tight_layout()
plt.savefig('model_results.png', dpi=300, bbox_inches='tight')
print("Model results saved as: model_results.png")

# Step 11: Save model summary
print("\n11. Saving model summary...")
with open('model_summary.txt', 'w') as f:
    f.write("MACHINE LEARNING MODEL SUMMARY\n")
    f.write("==============================\n\n")
    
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
    f.write(f"Random Forest RMSE: ${rf_metrics['rmse']:,.0f}\n\n")
    
    f.write("Feature Importance (Random Forest):\n")
    for idx, row in feature_importance.iterrows():
        f.write(f"{row['feature']}: {row['importance']:.4f}\n")

print("Model summary saved as: model_summary.txt")
print("\nModel building completed successfully!")
