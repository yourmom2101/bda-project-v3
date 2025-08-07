#!/usr/bin/env python3
"""
Advanced Feature Engineering for House Price Prediction
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib.pyplot as plt

print("=== ADVANCED FEATURE ENGINEERING ===")

# Load data
df = pd.read_csv("data/residential_cleaned_v2.csv")
print(f"Original dataset shape: {df.shape}")

# 1. BASIC FEATURE ENGINEERING
print("\n1. Creating basic engineered features...")

# Price per square foot
df['Price_per_sqft'] = df['Sale_price'] / df['Fin_sqft']

# Lot size per square foot of house
df['Lot_to_house_ratio'] = df['Lotsize'] / df['Fin_sqft']

# Total rooms (estimate)
df['Total_Rooms'] = df['Total_Bathrooms'] + (df['Fin_sqft'] / 300)  # Rough estimate

# House efficiency (price per square foot)
df['House_efficiency'] = df['Sale_price'] / df['Fin_sqft']

# 2. INTERACTION FEATURES
print("2. Creating interaction features...")

# District x Square footage interaction
df['District_Sqft_Interaction'] = df['District'].astype(str) + '_' + pd.cut(df['Fin_sqft'], bins=5, labels=['VS', 'S', 'M', 'L', 'VL']).astype(str)

# Age x Square footage interaction
df['Age_Sqft_Interaction'] = pd.cut(df['Property_Age'], bins=5, labels=['New', 'Recent', 'Middle', 'Old', 'Very_Old']).astype(str) + '_' + pd.cut(df['Fin_sqft'], bins=5, labels=['VS', 'S', 'M', 'L', 'VL']).astype(str)

# 3. TEMPORAL FEATURES
print("3. Creating temporal features...")

# Market trends (year effect)
df['Years_since_2010'] = df['Sale_Year'] - 2010

# Seasonal effects (if month data available)
if 'Sale_Month' in df.columns:
    df['Season'] = pd.cut(df['Sale_Month'], bins=4, labels=['Winter', 'Spring', 'Summer', 'Fall'])
else:
    # Create dummy seasonal feature based on year
    df['Season'] = df['Sale_Year'] % 4

# 4. CATEGORICAL ENCODING IMPROVEMENTS
print("4. Improving categorical encoding...")

# District encoding with frequency
district_counts = df['District'].value_counts()
df['District_Frequency'] = df['District'].map(district_counts)

# District encoding with mean price
district_mean_price = df.groupby('District')['Sale_price'].mean()
df['District_Mean_Price'] = df['District'].map(district_mean_price)

# 5. BINNING FEATURES
print("5. Creating binned features...")

# Square footage bins
df['Sqft_Bins'] = pd.cut(df['Fin_sqft'], bins=10, labels=False)

# Price bins
df['Price_Bins'] = pd.cut(df['Sale_price'], bins=10, labels=False)

# Age bins
df['Age_Bins'] = pd.cut(df['Property_Age'], bins=10, labels=False)

# 6. STATISTICAL FEATURES
print("6. Creating statistical features...")

# Z-score for outliers
df['Price_Z_Score'] = np.abs((df['Sale_price'] - df['Sale_price'].mean()) / df['Sale_price'].std())
df['Sqft_Z_Score'] = np.abs((df['Fin_sqft'] - df['Fin_sqft'].mean()) / df['Fin_sqft'].std())

# Percentile ranks
df['Price_Percentile'] = df['Sale_price'].rank(pct=True)
df['Sqft_Percentile'] = df['Fin_sqft'].rank(pct=True)

# 7. POLYNOMIAL FEATURES
print("7. Creating polynomial features...")

# Square footage squared
df['Fin_sqft_Squared'] = df['Fin_sqft'] ** 2

# Bathrooms squared
df['Bathrooms_Squared'] = df['Total_Bathrooms'] ** 2

# Age squared
df['Age_Squared'] = df['Property_Age'] ** 2

# 8. RATIO FEATURES
print("8. Creating ratio features...")

# Bathrooms per square foot
df['Bathrooms_per_sqft'] = df['Total_Bathrooms'] / df['Fin_sqft']

# Age to year ratio
df['Age_to_Year_Ratio'] = df['Property_Age'] / df['Sale_Year']

# 9. SELECT FINAL FEATURES
print("9. Selecting final feature set...")

# Original features
original_features = ['Fin_sqft', 'Total_Bathrooms', 'Lotsize', 'District', 'Property_Age', 'Sale_Year']

# Engineered features
engineered_features = [
    'Price_per_sqft', 'Lot_to_house_ratio', 'Total_Rooms', 'House_efficiency',
    'Years_since_2010', 'District_Frequency', 'District_Mean_Price',
    'Sqft_Bins', 'Price_Bins', 'Age_Bins',
    'Price_Z_Score', 'Sqft_Z_Score', 'Price_Percentile', 'Sqft_Percentile',
    'Fin_sqft_Squared', 'Bathrooms_Squared', 'Age_Squared',
    'Bathrooms_per_sqft', 'Age_to_Year_Ratio'
]

# Combine features
all_features = original_features + engineered_features

# Remove features that might cause issues
features_to_remove = ['Price_per_sqft', 'House_efficiency', 'Price_Bins', 'Price_Z_Score', 'Price_Percentile']
final_features = [f for f in all_features if f not in features_to_remove]

print(f"Original features: {len(original_features)}")
print(f"Engineered features: {len(engineered_features)}")
print(f"Final features: {len(final_features)}")

# 10. PREPARE DATA
print("10. Preparing data...")

# Handle missing values
df_clean = df[final_features + ['Sale_price']].dropna()

# Encode categorical variables
le_district = LabelEncoder()
df_clean['District'] = le_district.fit_transform(df_clean['District'])

# Prepare X and y
X = df_clean[final_features]
y = df_clean['Sale_price']

print(f"Final dataset shape: {X.shape}")

# 11. TRAIN AND EVALUATE
print("11. Training and evaluating models...")

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train models
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
xgb_model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42)

rf_model.fit(X_train_scaled, y_train)
xgb_model.fit(X_train_scaled, y_train)

# Evaluate
rf_pred = rf_model.predict(X_test_scaled)
xgb_pred = xgb_model.predict(X_test_scaled)

rf_r2 = r2_score(y_test, rf_pred)
xgb_r2 = r2_score(y_test, xgb_pred)

print(f"\nResults with engineered features:")
print(f"Random Forest R²: {rf_r2:.4f}")
print(f"XGBoost R²: {xgb_r2:.4f}")

# 12. FEATURE IMPORTANCE ANALYSIS
print("12. Analyzing feature importance...")

# XGBoost feature importance
importance_df = pd.DataFrame({
    'feature': final_features,
    'importance': xgb_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 10 most important features:")
for idx, row in importance_df.head(10).iterrows():
    print(f"{row['feature']}: {row['importance']:.4f}")

# 13. SAVE RESULTS
print("13. Saving results...")

# Save engineered dataset
df_clean.to_csv('residential_engineered.csv', index=False)

# Save feature importance
importance_df.to_csv('feature_importance_engineered.csv', index=False)

# Create visualization
plt.figure(figsize=(12, 8))
plt.barh(range(10), importance_df.head(10)['importance'])
plt.yticks(range(10), importance_df.head(10)['feature'])
plt.xlabel('Feature Importance')
plt.title('Top 10 Most Important Features (Engineered)')
plt.tight_layout()
plt.savefig('feature_importance_engineered.png', dpi=300, bbox_inches='tight')

print("\nFeature engineering completed!")
print(f"Engineered dataset saved as: residential_engineered.csv")
print(f"Feature importance saved as: feature_importance_engineered.csv")
print(f"Visualization saved as: feature_importance_engineered.png") 