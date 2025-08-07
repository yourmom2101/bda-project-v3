#!/usr/bin/env python3
"""
Data Cleaning Script V2 - with better price filtering
"""

import pandas as pd
import numpy as np
from datetime import datetime

print("=== DATA CLEANING PROCESS V2 ===")

# Load the residential data
print("Loading residential data...")
df = pd.read_csv("data/residential_properties.csv")
print(f"Original shape: {df.shape}")

# 1. REMOVE OBVIOUS OUTLIERS
print("\n1. Removing outliers...")

# Remove $0 sale prices
df = df[df["Sale_price"] > 0]
print(f"After removing $0 prices: {df.shape[0]} properties")

# Remove extremely low prices (<$10,000 - likely data errors or non-market sales)
df = df[df["Sale_price"] >= 10000]
print(f"After removing prices <$10K: {df.shape[0]} properties")

# Remove extremely high prices (>$10M)
df = df[df["Sale_price"] <= 10000000]
print(f"After removing prices >$10M: {df.shape[0]} properties")

# Remove invalid year built (0 or future years)
current_year = datetime.now().year
df = df[(df["Year_Built"] > 0) & (df["Year_Built"] <= current_year)]
print(f"After removing invalid years: {df.shape[0]} properties")

# Remove 0 square footage
df = df[df["Fin_sqft"] > 0]
print(f"After removing 0 sqft: {df.shape[0]} properties")

# 2. HANDLE MISSING VALUES
print("\n2. Handling missing values...")

# Drop CondoProject column (not relevant for residential)
df = df.drop("CondoProject", axis=1)

# Fill missing Style and Extwall with "Unknown"
df["Style"] = df["Style"].fillna("Unknown")
df["Extwall"] = df["Extwall"].fillna("Unknown")

print(f"Missing values after cleaning:")
print(df.isnull().sum())

# 3. CREATE NEW FEATURES
print("\n3. Creating new features...")

# Property age
df["Property_Age"] = current_year - df["Year_Built"]

# Price per square foot
df["Price_per_sqft"] = df["Sale_price"] / df["Fin_sqft"]

# Total bathrooms
df["Total_Bathrooms"] = df["Fbath"] + df["Hbath"]

# Sale year (extract from Sale_date)
df["Sale_Year"] = pd.to_datetime(df["Sale_date"]).dt.year

# 4. DATA VALIDATION
print("\n4. Data validation...")

# Check for duplicates
duplicates = df.duplicated(subset=["Address", "Sale_date"]).sum()
print(f"Duplicate address/sale_date combinations: {duplicates}")

# Remove duplicates
df = df.drop_duplicates(subset=["Address", "Sale_date"])
print(f"After removing duplicates: {df.shape[0]} properties")

# Validate bedrooms <= total rooms
invalid_bedrooms = (df["Bdrms"] > df["Nr_of_rms"]).sum()
print(f"Properties with bedrooms > total rooms: {invalid_bedrooms}")

# Fix invalid bedroom counts
df.loc[df["Bdrms"] > df["Nr_of_rms"], "Bdrms"] = df.loc[df["Bdrms"] > df["Nr_of_rms"], "Nr_of_rms"]

# 5. FINAL CLEANING STATS
print("\n5. Final dataset statistics:")
print(f"Final shape: {df.shape}")
print(f"Price range: ${df['Sale_price'].min():,} - ${df['Sale_price'].max():,}")
print(f"Year built range: {df['Year_Built'].min()} - {df['Year_Built'].max()}")
print(f"Square footage range: {df['Fin_sqft'].min():,} - {df['Fin_sqft'].max():,} sqft")

# Save cleaned dataset
df.to_csv("data/residential_cleaned_v2.csv", index=False)
print("\nCleaned dataset saved as: data/residential_cleaned_v2.csv")

# Create cleaning report
with open("cleaning_report_v2.txt", "w") as f:
    f.write("DATA CLEANING REPORT V2\n")
    f.write("=====================\n\n")
    f.write(f"Original dataset: 24,634 residential properties\n")
    f.write(f"Final dataset: {df.shape[0]} properties\n")
    f.write(f"Properties removed: {24634 - df.shape[0]}\n\n")
    f.write("Cleaning steps applied:\n")
    f.write("1. Removed $0 sale prices\n")
    f.write("2. Removed prices <$10,000 (unrealistic for real estate)\n")
    f.write("3. Removed prices >$10M\n")
    f.write("4. Removed invalid year built values\n")
    f.write("5. Removed 0 square footage properties\n")
    f.write("6. Filled missing Style and Extwall with 'Unknown'\n")
    f.write("7. Removed CondoProject column\n")
    f.write("8. Removed duplicate address/sale_date combinations\n")
    f.write("9. Fixed invalid bedroom counts\n")
    f.write("10. Created new features: Property_Age, Price_per_sqft, Total_Bathrooms, Sale_Year\n")

print("Cleaning report saved as: cleaning_report_v2.txt")
