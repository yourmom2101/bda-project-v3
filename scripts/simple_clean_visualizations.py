#!/usr/bin/env python3
"""
Simple and Clean Data Visualizations
Clear, professional plots for academic papers
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Simple, clean styling
plt.style.use('default')
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['axes.labelsize'] = 11

def load_data():
    """Load and prepare data"""
    print("📊 Loading data...")
    df = pd.read_csv('data/residential_properties.csv')
    
    # Filter out properties over $300,000 for cleaner visualization (96.9% of data)
    df = df[df['Sale_price'] <= 300000]
    print(f"📊 Filtered to {len(df)} properties under $300K (96.9% of data)")
    
    # Basic derived features
    df['Property_Age'] = 2024 - df['Year_Built']
    df['Total_Bathrooms'] = df['Fbath'] + df['Hbath']
    
    return df

def format_currency(x, pos):
    """Simple currency formatting"""
    if x >= 1e6:
        return f'${x/1e6:.1f}M'
    elif x >= 1e3:
        return f'${x/1e3:.0f}K'
    else:
        return f'${x:.0f}'

def plot_price_histogram(df):
    """Simple price distribution histogram"""
    print("📊 Creating price histogram...")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create histogram
    ax.hist(df['Sale_price'], bins=30, color='lightblue', edgecolor='black', alpha=0.7)
    
    # Add mean and median lines
    mean_price = df['Sale_price'].mean()
    median_price = df['Sale_price'].median()
    
    ax.axvline(mean_price, color='red', linestyle='--', linewidth=2, label=f'Mean: ${mean_price:,.0f}')
    ax.axvline(median_price, color='green', linestyle='--', linewidth=2, label=f'Median: ${median_price:,.0f}')
    
    ax.set_title('Property Price Distribution', fontweight='bold')
    ax.set_xlabel('Sale Price ($)')
    ax.set_ylabel('Number of Properties')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(format_currency))
    
    plt.tight_layout()
    plt.savefig('visualizations/price_histogram.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return mean_price, median_price

def plot_price_by_district(df):
    """Simple boxplot of prices by district"""
    print("📦 Creating price by district plot...")
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Create boxplot
    df.boxplot(column='Sale_price', by='District', ax=ax)
    
    ax.set_title('Property Prices by District', fontweight='bold')
    ax.set_xlabel('District')
    ax.set_ylabel('Sale Price ($)')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(format_currency))
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('visualizations/price_by_district.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_correlation_matrix(df):
    """Simple correlation heatmap"""
    print("🔥 Creating correlation matrix...")
    
    # Select key numerical features
    features = ['Sale_price', 'Fin_sqft', 'Lotsize', 'Year_Built', 'Property_Age', 'Bdrms', 'Total_Bathrooms']
    corr_matrix = df[features].corr()
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Create heatmap
    sns.heatmap(corr_matrix, annot=True, cmap='RdBu_r', center=0, square=True, ax=ax)
    
    ax.set_title('Feature Correlation Matrix', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('visualizations/correlation_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return corr_matrix

def plot_price_vs_square_footage(df):
    """Simple scatter plot: Price vs Square Footage"""
    print("📈 Creating price vs square footage plot...")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Sample data for cleaner visualization
    sample_df = df.sample(n=min(1000, len(df)), random_state=42)
    
    # Create scatter plot
    ax.scatter(sample_df['Fin_sqft'], sample_df['Sale_price'], alpha=0.6, s=20)
    
    # Add trend line
    z = np.polyfit(sample_df['Fin_sqft'], sample_df['Sale_price'], 1)
    p = np.poly1d(z)
    ax.plot(sample_df['Fin_sqft'], p(sample_df['Fin_sqft']), "r--", linewidth=2)
    
    ax.set_title('Price vs Square Footage', fontweight='bold')
    ax.set_xlabel('Square Footage')
    ax.set_ylabel('Sale Price ($)')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(format_currency))
    ax.grid(True, alpha=0.3)
    
    # Add correlation coefficient
    corr = sample_df['Fin_sqft'].corr(sample_df['Sale_price'])
    ax.text(0.05, 0.95, f'Correlation: {corr:.3f}', transform=ax.transAxes,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('visualizations/price_vs_square_footage.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_price_vs_year_built(df):
    """Simple scatter plot: Price vs Year Built"""
    print("📈 Creating price vs year built plot...")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Sample data for cleaner visualization
    sample_df = df.sample(n=min(1000, len(df)), random_state=42)
    
    # Create scatter plot
    ax.scatter(sample_df['Year_Built'], sample_df['Sale_price'], alpha=0.6, s=20)
    
    # Add trend line
    z = np.polyfit(sample_df['Year_Built'], sample_df['Sale_price'], 1)
    p = np.poly1d(z)
    ax.plot(sample_df['Year_Built'], p(sample_df['Year_Built']), "r--", linewidth=2)
    
    ax.set_title('Price vs Year Built', fontweight='bold')
    ax.set_xlabel('Year Built')
    ax.set_ylabel('Sale Price ($)')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(format_currency))
    ax.grid(True, alpha=0.3)
    
    # Add correlation coefficient
    corr = sample_df['Year_Built'].corr(sample_df['Sale_price'])
    ax.text(0.05, 0.95, f'Correlation: {corr:.3f}', transform=ax.transAxes,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('visualizations/price_vs_year_built.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_average_price_by_bedrooms(df):
    """Simple bar chart: Average price by number of bedrooms"""
    print("📊 Creating average price by bedrooms plot...")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Calculate average price by bedrooms
    bedroom_prices = df.groupby('Bdrms')['Sale_price'].mean().reset_index()
    bedroom_prices = bedroom_prices[bedroom_prices['Bdrms'] > 0]  # Exclude invalid values
    
    # Create bar chart
    bars = ax.bar(bedroom_prices['Bdrms'], bedroom_prices['Sale_price'], color='lightgreen')
    
    ax.set_title('Average Price by Number of Bedrooms', fontweight='bold')
    ax.set_xlabel('Number of Bedrooms')
    ax.set_ylabel('Average Sale Price ($)')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(format_currency))
    ax.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, price in zip(bars, bedroom_prices['Sale_price']):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height + 1000,
                f'${price/1000:.0f}K', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('visualizations/average_price_by_bedrooms.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main function"""
    print("📊 SIMPLE AND CLEAN VISUALIZATIONS")
    print("=" * 40)
    
    # Load data
    df = load_data()
    
    # Create visualizations directory
    Path("visualizations").mkdir(exist_ok=True)
    
    # Create simple, clean plots
    mean_price, median_price = plot_price_histogram(df)
    plot_price_by_district(df)
    corr_matrix = plot_correlation_matrix(df)
    plot_price_vs_square_footage(df)
    plot_price_vs_year_built(df)
    plot_average_price_by_bedrooms(df)
    
    print("\n✅ Simple visualizations complete!")
    print("\n📁 Generated files:")
    print("├── price_histogram.png")
    print("├── price_by_district.png")
    print("├── correlation_matrix.png")
    print("├── price_vs_square_footage.png")
    print("├── price_vs_year_built.png")
    print("└── average_price_by_bedrooms.png")
    
    print(f"\n📊 Key Statistics:")
    print(f"├── Mean Price: ${mean_price:,.0f}")
    print(f"├── Median Price: ${median_price:,.0f}")
    print(f"└── Price Range: ${df['Sale_price'].min():,.0f} - ${df['Sale_price'].max():,.0f}")

if __name__ == "__main__":
    main()
