#!/usr/bin/env python3
"""
Exploratory Data Analysis for Residential Property Sales
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Set up plotting style
plt.style.use('default')
sns.set_palette("husl")

print("=== EXPLORATORY DATA ANALYSIS ===")

# Load the cleaned data
print("Loading cleaned data...")
df = pd.read_csv("data/residential_cleaned_v2.csv")
print(f"Dataset shape: {df.shape}")

# 1. BASIC STATISTICS
print("\n=== BASIC STATISTICS ===")
print("Numeric columns summary:")
print(df.describe())

# 2. PRICE DISTRIBUTION ANALYSIS
print("\n=== PRICE DISTRIBUTION ===")
print(f"Price statistics:")
print(f"Mean: ${df['Sale_price'].mean():,.0f}")
print(f"Median: ${df['Sale_price'].median():,.0f}")
print(f"Std: ${df['Sale_price'].std():,.0f}")
print(f"Skewness: {df['Sale_price'].skew():.2f}")

# Create price distribution plot
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.hist(df['Sale_price'], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
plt.title('Distribution of Sale Prices')
plt.xlabel('Sale Price ($)')
plt.ylabel('Frequency')
plt.yscale('log')  # Log scale to see distribution better

plt.subplot(2, 2, 2)
plt.hist(df['Price_per_sqft'], bins=50, alpha=0.7, color='lightgreen', edgecolor='black')
plt.title('Distribution of Price per Square Foot')
plt.xlabel('Price per Sq Ft ($)')
plt.ylabel('Frequency')

plt.subplot(2, 2, 3)
plt.scatter(df['Fin_sqft'], df['Sale_price'], alpha=0.5, s=1)
plt.title('Sale Price vs Square Footage')
plt.xlabel('Square Footage')
plt.ylabel('Sale Price ($)')

plt.subplot(2, 2, 4)
plt.scatter(df['Property_Age'], df['Sale_price'], alpha=0.5, s=1)
plt.title('Sale Price vs Property Age')
plt.xlabel('Property Age (years)')
plt.ylabel('Sale Price ($)')

plt.tight_layout()
plt.savefig('price_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# 3. CORRELATION ANALYSIS
print("\n=== CORRELATION ANALYSIS ===")
numeric_cols = ['Sale_price', 'Fin_sqft', 'Property_Age', 'Price_per_sqft', 
                'Total_Bathrooms', 'Bdrms', 'Nr_of_rms', 'Lotsize', 'Year_Built']

correlation_matrix = df[numeric_cols].corr()
print("Correlation with Sale Price:")
price_correlations = correlation_matrix['Sale_price'].sort_values(ascending=False)
print(price_correlations)

# Create correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
            square=True, fmt='.2f')
plt.title('Correlation Matrix of Numeric Features')
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
plt.show()

# 4. CATEGORICAL VARIABLE ANALYSIS
print("\n=== CATEGORICAL VARIABLE ANALYSIS ===")

# District analysis
print("Top 10 Districts by Average Price:")
district_prices = df.groupby('District')['Sale_price'].agg(['mean', 'count']).sort_values('mean', ascending=False)
print(district_prices.head(10))

# Style analysis
print("\nTop 10 Property Styles by Average Price:")
style_prices = df.groupby('Style')['Sale_price'].agg(['mean', 'count']).sort_values('mean', ascending=False)
print(style_prices.head(10))

# Create categorical plots
plt.figure(figsize=(15, 10))

plt.subplot(2, 2, 1)
top_districts = district_prices.head(10)
plt.bar(range(len(top_districts)), top_districts['mean'], color='coral')
plt.title('Average Price by District (Top 10)')
plt.xlabel('District')
plt.ylabel('Average Price ($)')
plt.xticks(range(len(top_districts)), top_districts.index, rotation=45)

plt.subplot(2, 2, 2)
top_styles = style_prices.head(10)
plt.bar(range(len(top_styles)), top_styles['mean'], color='lightblue')
plt.title('Average Price by Style (Top 10)')
plt.xlabel('Style')
plt.ylabel('Average Price ($)')
plt.xticks(range(len(top_styles)), top_styles.index, rotation=45)

plt.subplot(2, 2, 3)
bathroom_prices = df.groupby('Total_Bathrooms')['Sale_price'].mean()
plt.bar(bathroom_prices.index, bathroom_prices.values, color='lightgreen')
plt.title('Average Price by Total Bathrooms')
plt.xlabel('Total Bathrooms')
plt.ylabel('Average Price ($)')

plt.subplot(2, 2, 4)
bedroom_prices = df.groupby('Bdrms')['Sale_price'].mean()
plt.bar(bedroom_prices.index, bedroom_prices.values, color='gold')
plt.title('Average Price by Bedrooms')
plt.xlabel('Bedrooms')
plt.ylabel('Average Price ($)')

plt.tight_layout()
plt.savefig('categorical_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# 5. TEMPORAL ANALYSIS
print("\n=== TEMPORAL ANALYSIS ===")
yearly_prices = df.groupby('Sale_Year')['Sale_price'].agg(['mean', 'count'])
print("Average Price by Sale Year:")
print(yearly_prices)

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(yearly_prices.index, yearly_prices['mean'], marker='o', linewidth=2, markersize=6)
plt.title('Average Sale Price by Year')
plt.xlabel('Sale Year')
plt.ylabel('Average Price ($)')
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(yearly_prices.index, yearly_prices['count'], marker='s', linewidth=2, markersize=6, color='orange')
plt.title('Number of Sales by Year')
plt.xlabel('Sale Year')
plt.ylabel('Number of Sales')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('temporal_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# 6. OUTLIER ANALYSIS
print("\n=== OUTLIER ANALYSIS ===")
print("Properties with highest prices:")
print(df.nlargest(5, 'Sale_price')[['Address', 'Sale_price', 'Fin_sqft', 'Year_Built', 'District']])

print("\nProperties with lowest prices:")
print(df.nsmallest(5, 'Sale_price')[['Address', 'Sale_price', 'Fin_sqft', 'Year_Built', 'District']])

# 7. SUMMARY STATISTICS
print("\n=== SUMMARY STATISTICS ===")
print(f"Total properties analyzed: {len(df):,}")
print(f"Price range: ${df['Sale_price'].min():,} - ${df['Sale_price'].max():,}")
print(f"Average price: ${df['Sale_price'].mean():,.0f}")
print(f"Median price: ${df['Sale_price'].median():,.0f}")
print(f"Average square footage: {df['Fin_sqft'].mean():,.0f} sqft")
print(f"Average property age: {df['Property_Age'].mean():.1f} years")
print(f"Number of districts: {df['District'].nunique()}")
print(f"Number of neighborhoods: {df['Nbhd'].nunique()}")

# Save summary to file
with open('eda_summary.txt', 'w') as f:
    f.write("EXPLORATORY DATA ANALYSIS SUMMARY\n")
    f.write("==================================\n\n")
    f.write(f"Dataset: {len(df):,} residential properties\n")
    f.write(f"Price range: ${df['Sale_price'].min():,} - ${df['Sale_price'].max():,}\n")
    f.write(f"Average price: ${df['Sale_price'].mean():,.0f}\n")
    f.write(f"Median price: ${df['Sale_price'].median():,.0f}\n\n")
    
    f.write("TOP CORRELATIONS WITH PRICE:\n")
    for col, corr in price_correlations.items():
        if col != 'Sale_price':
            f.write(f"{col}: {corr:.3f}\n")
    
    f.write(f"\nDistricts: {df['District'].nunique()}\n")
    f.write(f"Neighborhoods: {df['Nbhd'].nunique()}\n")
    f.write(f"Property styles: {df['Style'].nunique()}\n")

print("\nEDA completed! Check the generated plots and summary files.")
