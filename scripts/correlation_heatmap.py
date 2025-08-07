#!/usr/bin/env python3
"""
Correlation Matrix Heatmap
Clean, simple correlation analysis for academic papers
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set clean styling
plt.style.use('default')
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 10

def load_data():
    """Load and prepare data"""
    print("📊 Loading data...")
    df = pd.read_csv('data/residential_properties.csv')
    
    # Filter to properties under $300K (96.9% of data)
    df = df[df['Sale_price'] <= 300000]
    print(f"📊 Using {len(df)} properties under $300K")
    
    # Create derived features
    df['Property_Age'] = 2024 - df['Year_Built']
    df['Total_Bathrooms'] = df['Fbath'] + df['Hbath']
    df['Price_per_sqft'] = df['Sale_price'] / df['Fin_sqft'].replace(0, 1)
    
    return df

def create_correlation_heatmap(df):
    """Create correlation matrix heatmap"""
    print("🔥 Creating correlation matrix heatmap...")
    
    # Select key numerical features for correlation analysis
    features = [
        'Sale_price',      # Target variable
        'Fin_sqft',        # Square footage
        'Lotsize',         # Lot size
        'Year_Built',      # Year built
        'Property_Age',    # Property age
        'Bdrms',           # Number of bedrooms
        'Total_Bathrooms', # Total bathrooms
        'Stories',         # Number of stories
        'Price_per_sqft'   # Price per square foot
    ]
    
    # Create correlation matrix
    corr_matrix = df[features].corr()
    
    # Rename columns for better readability
    corr_matrix.columns = ['Price', 'SqFt', 'Lot', 'Year', 'Age', 'Beds', 'Baths', 'Stories', 'Price/SqFt']
    corr_matrix.index = ['Price', 'SqFt', 'Lot', 'Year', 'Age', 'Beds', 'Baths', 'Stories', 'Price/SqFt']
    
    # Create figure - much larger for better readability
    fig, ax = plt.subplots(figsize=(14, 12))
    
    # Create heatmap
    sns.heatmap(corr_matrix, 
                annot=True,           # Show correlation values
                cmap='RdBu_r',        # Red-Blue diverging colormap
                center=0,             # Center at 0
                square=True,          # Square cells
                linewidths=1,         # Thicker grid lines
                cbar_kws={"shrink": .8}, # Colorbar size
                ax=ax,
                fmt='.2f',            # Format to 2 decimal places
                annot_kws={'size': 12, 'weight': 'bold'}) # Larger, bold annotation font
    
    ax.set_title('Feature Correlation Matrix', fontweight='bold', fontsize=14)
    
    plt.tight_layout()
    plt.savefig('visualizations/correlation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return corr_matrix

def create_price_correlations_bar(df, corr_matrix):
    """Create bar chart of correlations with price"""
    print("📊 Creating price correlations bar chart...")
    
    # Get correlations with Price
    price_correlations = corr_matrix['Price'].sort_values(ascending=False)
    
    # Remove Price from the list (it will be 1.0)
    price_correlations = price_correlations[price_correlations.index != 'Price']
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create bar chart
    bars = ax.bar(range(len(price_correlations)), price_correlations.values, 
                  color=plt.cm.RdYlBu_r((price_correlations.values + 1) / 2))
    
    ax.set_xticks(range(len(price_correlations)))
    ax.set_xticklabels(price_correlations.index, rotation=45, ha='right', fontsize=10)
    ax.set_ylabel('Correlation Coefficient')
    ax.set_title('Correlation with Sale Price', fontweight='bold', fontsize=14)
    ax.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for i, (bar, corr) in enumerate(zip(bars, price_correlations.values)):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{corr:.3f}', ha='center', va='bottom', fontsize=9)
    
    # Color bars based on correlation strength
    for bar, corr in zip(bars, price_correlations.values):
        if corr > 0.5:
            bar.set_color('darkred')
        elif corr > 0.3:
            bar.set_color('red')
        elif corr > 0.1:
            bar.set_color('lightcoral')
        elif corr < -0.3:
            bar.set_color('darkblue')
        elif corr < -0.1:
            bar.set_color('lightblue')
        else:
            bar.set_color('lightgray')
    
    plt.tight_layout()
    plt.savefig('visualizations/price_correlations_bar.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main function"""
    print("🔥 CORRELATION MATRIX ANALYSIS")
    print("=" * 35)
    
    # Load data
    df = load_data()
    
    # Create visualizations directory
    Path("visualizations").mkdir(exist_ok=True)
    
    # Create correlation heatmap
    corr_matrix = create_correlation_heatmap(df)
    
    # Create price correlations bar chart
    create_price_correlations_bar(df, corr_matrix)
    
    print("\n✅ Correlation analysis complete!")
    print("\n📁 Generated files:")
    print("├── correlation_heatmap.png")
    print("└── price_correlations_bar.png")
    
    # Print key insights
    print(f"\n📊 Key Correlations with Sale Price:")
    price_correlations = corr_matrix['Price'].sort_values(ascending=False)
    price_correlations = price_correlations[price_correlations.index != 'Price']
    
    for feature, corr in price_correlations.items():
        strength = "Strong" if abs(corr) > 0.5 else "Moderate" if abs(corr) > 0.3 else "Weak"
        direction = "Positive" if corr > 0 else "Negative"
        print(f"├── {feature}: {corr:.3f} ({strength} {direction})")
    
    print(f"\n💡 Insights:")
    print(f"├── Strongest positive correlation: {price_correlations.index[0]} ({price_correlations.iloc[0]:.3f})")
    print(f"├── Strongest negative correlation: {price_correlations.index[-1]} ({price_correlations.iloc[-1]:.3f})")
    print(f"└── Features with correlation > 0.3: {len(price_correlations[abs(price_correlations) > 0.3])}")

if __name__ == "__main__":
    main()
