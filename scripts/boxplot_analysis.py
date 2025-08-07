#!/usr/bin/env python3
"""
Boxplot Analysis: Price by Region and Property Type
Clean, simple boxplots for academic papers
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
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['axes.labelsize'] = 11

def load_data():
    """Load and filter data"""
    print("📊 Loading data...")
    df = pd.read_csv('data/residential_properties.csv')
    
    # Filter to properties under $300K (96.9% of data)
    df = df[df['Sale_price'] <= 300000]
    print(f"📊 Using {len(df)} properties under $300K")
    
    # Create Property_Age feature
    df['Property_Age'] = 2024 - df['Year_Built']
    
    return df

def format_currency(x, pos):
    """Simple currency formatting"""
    if x >= 1e6:
        return f'${x/1e6:.1f}M'
    elif x >= 1e3:
        return f'${x/1e3:.0f}K'
    else:
        return f'${x:.0f}'

def plot_price_by_district(df):
    """Boxplot of prices by district"""
    print("📦 Creating price by district boxplot...")
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Create boxplot
    df.boxplot(column='Sale_price', by='District', ax=ax, grid=False)
    
    ax.set_title('Property Prices by District', fontweight='bold', fontsize=14)
    ax.set_xlabel('District', fontweight='bold')
    ax.set_ylabel('Sale Price ($)', fontweight='bold')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(format_currency))
    ax.grid(True, alpha=0.3)
    
    # Remove the default "Boxplot grouped by District" title
    ax.set_title('Property Prices by District', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('visualizations/price_by_district_boxplot.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_price_by_style(df):
    """Boxplot of prices by architectural style (top 8 styles)"""
    print("🏠 Creating price by architectural style boxplot...")
    
    # Get top 8 most common styles
    top_styles = df['Style'].value_counts().head(8).index
    
    # Filter data to top styles
    style_df = df[df['Style'].isin(top_styles)]
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Create boxplot
    style_df.boxplot(column='Sale_price', by='Style', ax=ax, grid=False)
    
    ax.set_title('Property Prices by Architectural Style (Top 8)', fontweight='bold', fontsize=14)
    ax.set_xlabel('Architectural Style', fontweight='bold')
    ax.set_ylabel('Sale Price ($)', fontweight='bold')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(format_currency))
    ax.grid(True, alpha=0.3)
    
    # Rotate x-axis labels for better readability
    plt.xticks(rotation=45, ha='right')
    
    # Remove the default title
    ax.set_title('Property Prices by Architectural Style (Top 8)', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('visualizations/price_by_style_boxplot.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_price_by_bedrooms(df):
    """Boxplot of prices by number of bedrooms"""
    print("🛏️ Creating price by bedrooms boxplot...")
    
    # Filter to valid bedroom counts
    bedroom_df = df[df['Bdrms'] > 0]
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Create boxplot
    bedroom_df.boxplot(column='Sale_price', by='Bdrms', ax=ax, grid=False)
    
    ax.set_title('Property Prices by Number of Bedrooms', fontweight='bold', fontsize=14)
    ax.set_xlabel('Number of Bedrooms', fontweight='bold')
    ax.set_ylabel('Sale Price ($)', fontweight='bold')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(format_currency))
    ax.grid(True, alpha=0.3)
    
    # Remove the default title
    ax.set_title('Property Prices by Number of Bedrooms', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('visualizations/price_by_bedrooms_boxplot.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_price_by_age_category(df):
    """Boxplot of prices by property age category"""
    print("🏗️ Creating price by age category boxplot...")
    
    # Create age categories
    df['Age_Category'] = pd.cut(df['Property_Age'], 
                               bins=[0, 50, 100, float('inf')],
                               labels=['Modern (0-50)', 'Mid-Century (51-100)', 'Historic (100+)'])
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Create boxplot
    df.boxplot(column='Sale_price', by='Age_Category', ax=ax, grid=False)
    
    ax.set_title('Property Prices by Age Category', fontweight='bold', fontsize=14)
    ax.set_xlabel('Property Age Category', fontweight='bold')
    ax.set_ylabel('Sale Price ($)', fontweight='bold')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(format_currency))
    ax.grid(True, alpha=0.3)
    
    # Remove the default title
    ax.set_title('Property Prices by Age Category', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('visualizations/price_by_age_boxplot.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main function"""
    print("📦 BOXPLOT ANALYSIS")
    print("=" * 30)
    
    # Load data
    df = load_data()
    
    # Create visualizations directory
    Path("visualizations").mkdir(exist_ok=True)
    
    # Create boxplots
    plot_price_by_district(df)
    plot_price_by_style(df)
    plot_price_by_bedrooms(df)
    plot_price_by_age_category(df)
    
    print("\n✅ Boxplot analysis complete!")
    print("\n📁 Generated files:")
    print("├── price_by_district_boxplot.png")
    print("├── price_by_style_boxplot.png")
    print("├── price_by_bedrooms_boxplot.png")
    print("└── price_by_age_boxplot.png")
    
    # Print summary statistics
    print(f"\n📊 Summary Statistics (Properties under $300K):")
    print(f"├── Total properties: {len(df):,}")
    print(f"├── Mean price: ${df['Sale_price'].mean():,.0f}")
    print(f"├── Median price: ${df['Sale_price'].median():,.0f}")
    print(f"└── Price range: ${df['Sale_price'].min():,.0f} - ${df['Sale_price'].max():,.0f}")

if __name__ == "__main__":
    main()
