#!/usr/bin/env python3
"""
Simple Data Exploration Script for Property Sales Data
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load the data
print("Loading data...")
df = pd.read_csv("../Desktop/archive/2002-2018-property-sales-data.csv")

print(f"Dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

# Basic info
print("\n=== BASIC DATASET INFO ===")
print(df.info())

# Check for missing values
print("\n=== MISSING VALUES ===")
missing_values = df.isnull().sum()
print(missing_values[missing_values > 0])

# Property types distribution
print("\n=== PROPERTY TYPES ===")
print(df["PropType"].value_counts())

# Sales price statistics
print("\n=== SALES PRICE STATISTICS ===")
print(df["Sale_price"].describe())

# Year built statistics
print("\n=== YEAR BUILT STATISTICS ===")
print(df["Year_Built"].describe())

# Sample of the data
print("\n=== SAMPLE DATA (first 5 rows) ===")
print(df.head())
