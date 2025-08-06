#!/usr/bin/env python3
"""
Filter data to keep only residential properties
"""

import pandas as pd

# Load the data
print("Loading data...")
df = pd.read_csv("../Desktop/archive/2002-2018-property-sales-data.csv")

print(f"Original dataset shape: {df.shape}")

# Filter to residential only
residential_df = df[df["PropType"] == "Residential"].copy()

print(f"Residential only dataset shape: {residential_df.shape}")
print(f"Removed {df.shape[0] - residential_df.shape[0]} non-residential properties")

# Save filtered dataset
residential_df.to_csv("residential_properties.csv", index=False)
print("Saved filtered dataset as residential_properties.csv")

# Show property type distribution after filtering
print("\nProperty types in filtered dataset:")
print(residential_df["PropType"].value_counts())
