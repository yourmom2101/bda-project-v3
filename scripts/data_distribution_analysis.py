#!/usr/bin/env python3
"""
Data Distribution Analysis with Visualizations
Comprehensive analysis of property characteristics and distributions
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Configure matplotlib for better number formatting
plt.rcParams['axes.formatter.useoffset'] = False
plt.rcParams['axes.formatter.use_mathtext'] = False

def load_and_prepare_data():
    """Load and prepare the dataset for analysis"""
    print("📊 Loading and preparing data...")
    
    # Load data
    df = pd.read_csv('data/residential_properties.csv')
    
    # Convert sale date to datetime
    df['Sale_date'] = pd.to_datetime(df['Sale_date'])
    
    # Create derived features
    df['Property_Age'] = 2024 - df['Year_Built']
    df['Total_Bathrooms'] = df['Fbath'] + df['Hbath']
    df['Sale_Year'] = df['Sale_date'].dt.year
    df['Price_per_sqft'] = df['Sale_price'] / df['Fin_sqft'].replace(0, 1)
    
    # Create price categories
    df['Price_Category'] = pd.cut(df['Sale_price'], 
                                 bins=[0, 50000, 100000, 200000, 500000, float('inf')],
                                 labels=['Under $50K', '$50K-$100K', '$100K-$200K', '$200K-$500K', '$500K+'])
    
    # Create age categories
    df['Age_Category'] = pd.cut(df['Property_Age'], 
                               bins=[0, 50, 100, float('inf')],
                               labels=['Modern (0-50)', 'Mid-Century (51-100)', 'Historic (100+)'])
    
    # Create size categories
    df['Size_Category'] = pd.cut(df['Fin_sqft'], 
                                bins=[0, 1000, 1500, 2000, 3000, float('inf')],
                                labels=['Small (<1K)', 'Medium (1K-1.5K)', 'Large (1.5K-2K)', 'XL (2K-3K)', 'Mansion (3K+)'])
    
    return df

def format_currency(x, pos):
    """Format numbers as currency"""
    if x >= 1e6:
        return f'${x/1e6:.1f}M'
    elif x >= 1e3:
        return f'${x/1e3:.0f}K'
    else:
        return f'${x:.0f}'

def analyze_price_distribution(df):
    """Analyze and visualize price distribution"""
    print("💰 Analyzing price distribution...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Property Price Distribution Analysis', fontsize=16, fontweight='bold')
    
    # 1. Price histogram
    axes[0, 0].hist(df['Sale_price'], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0, 0].set_title('Price Distribution (All Properties)')
    axes[0, 0].set_xlabel('Sale Price ($)')
    axes[0, 0].set_ylabel('Number of Properties')
    axes[0, 0].axvline(df['Sale_price'].median(), color='red', linestyle='--', label=f'Median: ${df["Sale_price"].median():,.0f}')
    axes[0, 0].legend()
    
    # Format x-axis for better readability
    axes[0, 0].xaxis.set_major_formatter(plt.FuncFormatter(format_currency))
    
    # 2. Price categories pie chart
    price_counts = df['Price_Category'].value_counts()
    axes[0, 1].pie(price_counts.values, labels=price_counts.index, autopct='%1.1f%%', startangle=90)
    axes[0, 1].set_title('Properties by Price Category')
    
    # 3. Price vs Square Footage scatter
    sample_df = df.sample(n=1000)  # Sample for better visualization
    axes[1, 0].scatter(sample_df['Fin_sqft'], sample_df['Sale_price'], alpha=0.6, s=20)
    axes[1, 0].set_title('Price vs Square Footage')
    axes[1, 0].set_xlabel('Square Footage')
    axes[1, 0].set_ylabel('Sale Price ($)')
    
    # Format y-axis for better readability
    axes[1, 0].yaxis.set_major_formatter(plt.FuncFormatter(format_currency))
    
    # 4. Price statistics by district
    district_prices = df.groupby('District')['Sale_price'].agg(['mean', 'median', 'count']).sort_values('mean', ascending=False)
    axes[1, 1].bar(range(len(district_prices)), district_prices['mean'], color='lightcoral')
    axes[1, 1].set_title('Average Price by District')
    axes[1, 1].set_xlabel('District')
    axes[1, 1].set_ylabel('Average Price ($)')
    axes[1, 1].set_xticks(range(len(district_prices)))
    axes[1, 1].set_xticklabels(district_prices.index, rotation=45)
    
    # Format y-axis for better readability
    axes[1, 1].yaxis.set_major_formatter(plt.FuncFormatter(format_currency))
    
    plt.tight_layout()
    plt.savefig('visualizations/price_distribution_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return price_counts

def analyze_property_characteristics(df):
    """Analyze and visualize property characteristics"""
    print("🏠 Analyzing property characteristics...")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Property Characteristics Distribution', fontsize=16, fontweight='bold')
    
    # 1. Architectural styles
    style_counts = df['Style'].value_counts().head(10)
    axes[0, 0].barh(range(len(style_counts)), style_counts.values, color='lightgreen')
    axes[0, 0].set_yticks(range(len(style_counts)))
    axes[0, 0].set_yticklabels(style_counts.index)
    axes[0, 0].set_title('Top 10 Architectural Styles')
    axes[0, 0].set_xlabel('Number of Properties')
    
    # 2. Exterior wall materials
    wall_counts = df['Extwall'].value_counts()
    axes[0, 1].pie(wall_counts.values, labels=wall_counts.index, autopct='%1.1f%%', startangle=90)
    axes[0, 1].set_title('Exterior Wall Materials')
    
    # 3. Property age distribution
    age_counts = df['Age_Category'].value_counts()
    axes[0, 2].bar(age_counts.index, age_counts.values, color='gold')
    axes[0, 2].set_title('Properties by Age Category')
    axes[0, 2].set_ylabel('Number of Properties')
    axes[0, 2].tick_params(axis='x', rotation=45)
    
    # 4. Size categories
    size_counts = df['Size_Category'].value_counts()
    axes[1, 0].bar(size_counts.index, size_counts.values, color='lightblue')
    axes[1, 0].set_title('Properties by Size Category')
    axes[1, 0].set_ylabel('Number of Properties')
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # 5. Number of stories
    story_counts = df['Stories'].value_counts().sort_index()
    axes[1, 1].bar(story_counts.index, story_counts.values, color='lightcoral')
    axes[1, 1].set_title('Properties by Number of Stories')
    axes[1, 1].set_xlabel('Stories')
    axes[1, 1].set_ylabel('Number of Properties')
    
    # 6. Bedroom distribution
    bedroom_counts = df['Bdrms'].value_counts().sort_index()
    axes[1, 2].bar(bedroom_counts.index, bedroom_counts.values, color='plum')
    axes[1, 2].set_title('Properties by Number of Bedrooms')
    axes[1, 2].set_xlabel('Bedrooms')
    axes[1, 2].set_ylabel('Number of Properties')
    
    plt.tight_layout()
    plt.savefig('visualizations/property_characteristics_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return style_counts, wall_counts, age_counts, size_counts

def analyze_temporal_trends(df):
    """Analyze and visualize temporal trends"""
    print("📅 Analyzing temporal trends...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Temporal Analysis of Property Sales', fontsize=16, fontweight='bold')
    
    # 1. Sales volume by year
    yearly_sales = df['Sale_Year'].value_counts().sort_index()
    axes[0, 0].plot(yearly_sales.index, yearly_sales.values, marker='o', linewidth=2, markersize=6)
    axes[0, 0].set_title('Sales Volume by Year')
    axes[0, 0].set_xlabel('Year')
    axes[0, 0].set_ylabel('Number of Sales')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Average price by year
    yearly_prices = df.groupby('Sale_Year')['Sale_price'].mean()
    axes[0, 1].plot(yearly_prices.index, yearly_prices.values, marker='s', linewidth=2, markersize=6, color='orange')
    axes[0, 1].set_title('Average Price by Year')
    axes[0, 1].set_xlabel('Year')
    axes[0, 1].set_ylabel('Average Price ($)')
    axes[0, 1].yaxis.set_major_formatter(plt.FuncFormatter(format_currency))
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Sales by month (seasonal pattern)
    monthly_sales = df['Sale_date'].dt.month.value_counts().sort_index()
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    axes[1, 0].bar(month_names, monthly_sales.values, color='lightgreen')
    axes[1, 0].set_title('Sales by Month (Seasonal Pattern)')
    axes[1, 0].set_xlabel('Month')
    axes[1, 0].set_ylabel('Number of Sales')
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # 4. Price trends by district over time
    district_yearly = df.groupby(['District', 'Sale_Year'])['Sale_price'].mean().unstack()
    district_yearly.plot(kind='line', ax=axes[1, 1], marker='o', markersize=4)
    axes[1, 1].set_title('Price Trends by District')
    axes[1, 1].set_xlabel('Year')
    axes[1, 1].set_ylabel('Average Price ($)')
    axes[1, 1].yaxis.set_major_formatter(plt.FuncFormatter(format_currency))
    axes[1, 1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('visualizations/temporal_trends_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return yearly_sales, yearly_prices, monthly_sales

def analyze_geographic_distribution(df):
    """Analyze and visualize geographic distribution"""
    print("🗺️ Analyzing geographic distribution...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Geographic Distribution Analysis', fontsize=16, fontweight='bold')
    
    # 1. Properties by district
    district_counts = df['District'].value_counts().sort_index()
    axes[0, 0].bar(district_counts.index, district_counts.values, color='skyblue')
    axes[0, 0].set_title('Properties by District')
    axes[0, 0].set_xlabel('District')
    axes[0, 0].set_ylabel('Number of Properties')
    
    # 2. Average price by district
    district_prices = df.groupby('District')['Sale_price'].mean().sort_values(ascending=False)
    axes[0, 1].bar(range(len(district_prices)), district_prices.values, color='lightcoral')
    axes[0, 1].set_title('Average Price by District')
    axes[0, 1].set_xlabel('District')
    axes[0, 1].set_ylabel('Average Price ($)')
    axes[0, 1].set_xticks(range(len(district_prices)))
    axes[0, 1].set_xticklabels(district_prices.index)
    axes[0, 1].yaxis.set_major_formatter(plt.FuncFormatter(format_currency))
    
    # 3. Price per square foot by district
    district_ppsf = df.groupby('District')['Price_per_sqft'].mean().sort_values(ascending=False)
    axes[1, 0].bar(range(len(district_ppsf)), district_ppsf.values, color='lightgreen')
    axes[1, 0].set_title('Price per Square Foot by District')
    axes[1, 0].set_xlabel('District')
    axes[1, 0].set_ylabel('Price per Sq Ft ($)')
    axes[1, 0].set_xticks(range(len(district_ppsf)))
    axes[1, 0].set_xticklabels(district_ppsf.index)
    
    # 4. Property age by district
    district_age = df.groupby('District')['Property_Age'].mean().sort_values(ascending=False)
    axes[1, 1].bar(range(len(district_age)), district_age.values, color='gold')
    axes[1, 1].set_title('Average Property Age by District')
    axes[1, 1].set_xlabel('District')
    axes[1, 1].set_ylabel('Average Age (years)')
    axes[1, 1].set_xticks(range(len(district_age)))
    axes[1, 1].set_xticklabels(district_age.index)
    
    plt.tight_layout()
    plt.savefig('visualizations/geographic_distribution_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return district_counts, district_prices, district_ppsf, district_age

def create_summary_statistics(df):
    """Create comprehensive summary statistics"""
    print("📋 Creating summary statistics...")
    
    # Calculate percentages for key characteristics
    total_properties = len(df)
    
    # Price categories
    price_percentages = df['Price_Category'].value_counts(normalize=True) * 100
    
    # Age categories
    age_percentages = df['Age_Category'].value_counts(normalize=True) * 100
    
    # Size categories
    size_percentages = df['Size_Category'].value_counts(normalize=True) * 100
    
    # Architectural styles (top 10)
    style_percentages = df['Style'].value_counts(normalize=True).head(10) * 100
    
    # Exterior wall materials
    wall_percentages = df['Extwall'].value_counts(normalize=True) * 100
    
    # Number of stories
    story_percentages = df['Stories'].value_counts(normalize=True) * 100
    
    # Number of bedrooms
    bedroom_percentages = df['Bdrms'].value_counts(normalize=True) * 100
    
    # Districts
    district_percentages = df['District'].value_counts(normalize=True) * 100
    
    # Create summary report
    summary_report = f"""
# 📊 COMPREHENSIVE PROPERTY DISTRIBUTION ANALYSIS

## 🏠 Dataset Overview
- **Total Properties**: {total_properties:,}
- **Time Period**: {df['Sale_date'].min().strftime('%Y-%m')} to {df['Sale_date'].max().strftime('%Y-%m')}
- **Price Range**: ${df['Sale_price'].min():,} to ${df['Sale_price'].max():,}
- **Average Price**: ${df['Sale_price'].mean():,.0f}
- **Median Price**: ${df['Sale_price'].median():,.0f}

## 💰 Price Distribution
{price_percentages.to_string()}

## 🏗️ Property Age Distribution
{age_percentages.to_string()}

## 📏 Size Distribution
{size_percentages.to_string()}

## 🏛️ Top 10 Architectural Styles
{style_percentages.to_string()}

## 🧱 Exterior Wall Materials
{wall_percentages.to_string()}

## 🏢 Number of Stories
{story_percentages.to_string()}

## 🛏️ Number of Bedrooms
{bedroom_percentages.to_string()}

## 🗺️ Geographic Distribution by District
{district_percentages.to_string()}

## 📈 Key Insights

### Most Common Property Types:
1. **{style_percentages.index[0]}**: {style_percentages.iloc[0]:.1f}% of properties
2. **{style_percentages.index[1]}**: {style_percentages.iloc[1]:.1f}% of properties
3. **{style_percentages.index[2]}**: {style_percentages.iloc[2]:.1f}% of properties

### Price Segments:
- **Affordable (Under $100K)**: {price_percentages['Under $50K'] + price_percentages['$50K-$100K']:.1f}% of market
- **Mid-Range ($100K-$200K)**: {price_percentages['$100K-$200K']:.1f}% of market
- **High-End ($200K+)**: {price_percentages['$200K-$500K'] + price_percentages['$500K+']:.1f}% of market

### Property Age:
- **Modern Properties (0-50 years)**: {age_percentages['Modern (0-50)']:.1f}% of market
- **Mid-Century (51-100 years)**: {age_percentages['Mid-Century (51-100)']:.1f}% of market
- **Historic (100+ years)**: {age_percentages['Historic (100+)']:.1f}% of market

### Size Distribution:
- **Small Properties (<1,500 sq ft)**: {size_percentages['Small (<1K)'] + size_percentages['Medium (1K-1.5K)']:.1f}% of market
- **Large Properties (1,500+ sq ft)**: {size_percentages['Large (1.5K-2K)'] + size_percentages['XL (2K-3K)'] + size_percentages['Mansion (3K+)']:.1f}% of market

### Construction Materials:
- **Frame Construction**: {wall_percentages['Frame']:.1f}% of properties
- **Brick Construction**: {wall_percentages['Brick']:.1f}% of properties
- **Other Materials**: {100 - wall_percentages['Frame'] - wall_percentages['Brick']:.1f}% of properties

### Geographic Distribution:
- **Most Active District**: District {district_percentages.index[0]} ({district_percentages.iloc[0]:.1f}% of sales)
- **Least Active District**: District {district_percentages.index[-1]} ({district_percentages.iloc[-1]:.1f}% of sales)

## 🎯 Market Characteristics Summary

This market is characterized by:
1. **Affordable housing focus** with {price_percentages['$100K-$200K']:.1f}% of properties in the $100K-$200K range
2. **Established neighborhoods** with {age_percentages['Mid-Century (51-100)'] + age_percentages['Historic (100+)']:.1f}% of properties over 50 years old
3. **Moderate-sized homes** with {size_percentages['Medium (1K-1.5K)'] + size_percentages['Large (1.5K-2K)']:.1f}% of properties between 1,000-2,000 sq ft
4. **Traditional construction** with {wall_percentages['Frame'] + wall_percentages['Brick']:.1f}% using frame or brick construction
5. **Family-oriented properties** with {bedroom_percentages[3] + bedroom_percentages[4]:.1f}% having 3-4 bedrooms
"""
    
    # Save summary report
    with open('reports/property_distribution_summary.txt', 'w') as f:
        f.write(summary_report)
    
    print("✅ Summary report saved to reports/property_distribution_summary.txt")
    
    return summary_report

def main():
    """Main execution function"""
    print("📊 PROPERTY DISTRIBUTION ANALYSIS")
    print("=" * 50)
    print("Comprehensive Analysis with Visualizations")
    print("=" * 50)
    
    # Load and prepare data
    df = load_and_prepare_data()
    
    # Create visualizations directory if it doesn't exist
    Path("visualizations").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)
    
    # Run analyses
    price_counts = analyze_price_distribution(df)
    style_counts, wall_counts, age_counts, size_counts = analyze_property_characteristics(df)
    yearly_sales, yearly_prices, monthly_sales = analyze_temporal_trends(df)
    district_counts, district_prices, district_ppsf, district_age = analyze_geographic_distribution(df)
    
    # Create summary statistics
    summary_report = create_summary_statistics(df)
    
    print("\n🎉 Analysis complete!")
    print("\n📁 Generated files:")
    print("├── visualizations/price_distribution_analysis.png")
    print("├── visualizations/property_characteristics_analysis.png")
    print("├── visualizations/temporal_trends_analysis.png")
    print("├── visualizations/geographic_distribution_analysis.png")
    print("└── reports/property_distribution_summary.txt")
    
    print("\n📊 Key Findings:")
    print(f"├── {price_counts['$100K-$200K']/len(df)*100:.1f}% of properties are in the $100K-$200K range")
    print(f"├── {age_counts['Mid-Century (51-100)']/len(df)*100:.1f}% of properties are 51-100 years old")
    print(f"├── {style_counts.iloc[0]/len(df)*100:.1f}% of properties are {style_counts.index[0]} style")
    print(f"├── {wall_counts['Frame']/len(df)*100:.1f}% of properties have frame construction")
    print(f"└── {district_counts.iloc[0]/len(df)*100:.1f}% of sales are in District {district_counts.index[0]}")

if __name__ == "__main__":
    main() 