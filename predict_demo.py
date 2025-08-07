#!/usr/bin/env python3
"""
House Price Prediction Demo
Demonstrates how to use saved models for making predictions
"""

import sys
import os

# Add the results directory to the path
sys.path.append('results/models')

try:
    from prediction_function import predict_house_price
    print("✅ Successfully loaded prediction function!")
except ImportError:
    print("❌ Error: Could not load prediction function.")
    print("   Make sure to run 'python scripts/model_persistence.py' first.")
    sys.exit(1)

def main():
    print("🏠 HOUSE PRICE PREDICTION DEMO")
    print("=" * 40)
    
    # Example predictions
    examples = [
        {
            'name': 'Small House',
            'fin_sqft': 1200,
            'total_bathrooms': 2,
            'lotsize': 3000,
            'district': 'Suburb',
            'property_age': 10,
            'sale_year': 2023
        },
        {
            'name': 'Medium House',
            'fin_sqft': 2000,
            'total_bathrooms': 3,
            'lotsize': 5000,
            'district': 'Downtown',
            'property_age': 15,
            'sale_year': 2023
        },
        {
            'name': 'Large House',
            'fin_sqft': 3500,
            'total_bathrooms': 4,
            'lotsize': 8000,
            'district': 'Upscale',
            'property_age': 5,
            'sale_year': 2023
        }
    ]
    
    print("\n📊 Making predictions for example properties...")
    
    for example in examples:
        print(f"\n🏡 {example['name']}:")
        print(f"   Square Feet: {example['fin_sqft']:,}")
        print(f"   Bathrooms: {example['total_bathrooms']}")
        print(f"   Lot Size: {example['lotsize']:,}")
        print(f"   District: {example['district']}")
        print(f"   Age: {example['property_age']} years")
        print(f"   Sale Year: {example['sale_year']}")
        
        try:
            result = predict_house_price(
                fin_sqft=example['fin_sqft'],
                total_bathrooms=example['total_bathrooms'],
                lotsize=example['lotsize'],
                district=example['district'],
                property_age=example['property_age'],
                sale_year=example['sale_year']
            )
            
            print("   📈 Predictions:")
            for key, value in result.items():
                print(f"     {key}: {value}")
                
        except Exception as e:
            print(f"   ❌ Prediction failed: {str(e)}")
    
    print("\n🎯 Key Insights:")
    print("   • Random Forest typically provides more accurate predictions")
    print("   • Location (District) significantly affects price")
    print("   • Size (square footage) is the strongest predictor")
    print("   • Use Random Forest for most reliable estimates")
    
    print("\n🚀 To make your own predictions:")
    print("   from results.models.prediction_function import predict_house_price")
    print("   result = predict_house_price(2000, 3, 5000, 'District_Name', 15, 2023)")

if __name__ == "__main__":
    main() 