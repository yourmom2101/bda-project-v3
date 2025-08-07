#!/usr/bin/env python3
"""
Simple EDA without interactive plots
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

print("=== SIMPLE EXPLORATORY DATA ANALYSIS ===")

# Load the cleaned data
df = pd.read_csv("data/residential_cleaned_v2.csv")
print(f"Dataset shape: {df.shape}")

# 1. BASIC STATISTICS
print("\n=== BASIC STATISTICS ===")
print("Price statistics:")
print(f"Mean: ${df['Sale_price'].mean():,.0f}")
print(f"Median: ${df['Sale_price'].median():,.0f}")
print(f"Std: ${df['Sale_price'].std():,.0f}")
print(f"Min: ${df['Sale_price'].min():,.0f}")
print(f"Max: ${df['Sale_price'].max():,.0f}")

# 2. CORRELATION ANALYSIS
print("\n=== CORRELATION ANALYSIS ===")
numeric_cols = ['Sale_price', 'Fin_sqft', 'Property_Age', 'Price_per_sqft', 
                'Total_Bathrooms', 'Bdrms', 'Nr_of_rms', 'Lotsize', 'Year_Built']

correlation_matrix = df[numeric_cols].corr()
price_correlations = correlation_matrix['Sale_price'].sort_values(ascending=False)
print("Correlation with Sale Price:")
for col, corr in price_correlations.items():
    if col != 'Sale_price':
        print(f"{col}: {corr:.3f}")

# 3. CATEGORICAL ANALYSIS
print("\n=== CATEGORICAL ANALYSIS ===")
print("Top 5 Districts by Average Price:")
district_prices = df.groupby('District')['Sale_price'].agg(['mean', 'count']).sort_values('mean', ascending=False)
print(district_prices.head())

print("\nTop 5 Property Styles by Average Price:")
style_prices = df.groupby('Style')['Sale_price'].agg(['mean', 'count']).sort_values('mean', ascending=False)
print(style_prices.head())

# 4. TEMPORAL ANALYSIS
print("\n=== TEMPORAL ANALYSIS ===")
yearly_prices = df.groupby('Sale_Year')['Sale_price'].agg(['mean', 'count'])
print("Average Price by Sale Year:")
print(yearly_prices)

# 5. CREATE SIMPLE PLOTS (save without showing)
plt.figure(figsize=(15, 10))

# Price distribution
plt.subplot(2, 3, 1)
plt.hist(df['Sale_price'], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
plt.title('Distribution of Sale Prices')
plt.xlabel('Sale Price ($)')
plt.ylabel('Frequency')

# Price vs Square Footage
plt.subplot(2, 3, 2)
plt.scatter(df['Fin_sqft'], df['Sale_price'], alpha=0.3, s=1)
plt.title('Sale Price vs Square Footage')
plt.xlabel('Square Footage')
plt.ylabel('Sale Price ($)')

# Price vs Property Age
plt.subplot(2, 3, 3)
plt.scatter(df['Property_Age'], df['Sale_price'], alpha=0.3, s=1)
plt.title('Sale Price vs Property Age')
plt.xlabel('Property Age (years)')
plt.ylabel('Sale Price ($)')

# Price vs Bathrooms
plt.subplot(2, 3, 4)
bathroom_prices = df.groupby('Total_Bathrooms')['Sale_price'].mean()
plt.bar(bathroom_prices.index, bathroom_prices.values, color='lightgreen')
plt.title('Average Price by Total Bathrooms')
plt.xlabel('Total Bathrooms')
plt.ylabel('Average Price ($)')

# Price vs Bedrooms
plt.subplot(2, 3, 5)
bedroom_prices = df.groupby('Bdrms')['Sale_price'].mean()
plt.bar(bedroom_prices.index, bedroom_prices.values, color='gold')
plt.title('Average Price by Bedrooms')
plt.xlabel('Bedrooms')
plt.ylabel('Average Price ($)')

# Price over time
plt.subplot(2, 3, 6)
plt.plot(yearly_prices.index, yearly_prices['mean'], marker='o', linewidth=2, markersize=6)
plt.title('Average Sale Price by Year')
plt.xlabel('Sale Year')
plt.ylabel('Average Price ($)')
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig('eda_summary_plots.png', dpi=300, bbox_inches='tight')
print("\nPlots saved as: eda_summary_plots.png")

# 6. SAVE DETAILED SUMMARY
with open('eda_detailed_summary.txt', 'w') as f:
    f.write("EXPLORATORY DATA ANALYSIS - DETAILED SUMMARY\n")
    f.write("=============================================\n\n")
    
    f.write(f"Dataset Overview:\n")
    f.write(f"Total properties: {len(df):,}\n")
    f.write(f"Price range: ${df['Sale_price'].min():,} - ${df['Sale_price'].max():,}\n")
    f.write(f"Average price: ${df['Sale_price'].mean():,.0f}\n")
    f.write(f"Median price: ${df['Sale_price'].median():,.0f}\n")
    f.write(f"Standard deviation: ${df['Sale_price'].std():,.0f}\n\n")
    
    f.write("Key Correlations with Price:\n")
    for col, corr in price_correlations.items():
        if col != 'Sale_price':
            f.write(f"{col}: {corr:.3f}\n")
    
    f.write(f"\nProperty Characteristics:\n")
    f.write(f"Average square footage: {df['Fin_sqft'].mean():,.0f} sqft\n")
    f.write(f"Average property age: {df['Property_Age'].mean():.1f} years\n")
    f.write(f"Average bedrooms: {df['Bdrms'].mean():.1f}\n")
    f.write(f"Average bathrooms: {df['Total_Bathrooms'].mean():.1f}\n")
    
    f.write(f"\nGeographic Distribution:\n")
    f.write(f"Number of districts: {df['District'].nunique()}\n")
    f.write(f"Number of neighborhoods: {df['Nbhd'].nunique()}\n")
    
    f.write(f"\nTemporal Distribution:\n")
    f.write(f"Sale years: {df['Sale_Year'].min()} - {df['Sale_Year'].max()}\n")
    f.write(f"Most active year: {yearly_prices['count'].idxmax()} ({yearly_prices['count'].max():,} sales)\n")

print("Detailed summary saved as: eda_detailed_summary.txt")
print("\nEDA completed successfully!")
