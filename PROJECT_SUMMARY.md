# House Price Prediction Project Summary

## Project Overview

This machine learning project predicts residential property sale prices using Linear Regression and Random Forest models. The analysis focuses on a dataset of residential properties from Milwaukee (2002-2022) to understand the factors that influence house prices.

## Learning Objectives

- **Data Cleaning**: Implement comprehensive data preprocessing techniques
- **Feature Engineering**: Create derived features to improve model performance
- **Model Training**: Train and compare Linear Regression and Random Forest models
- **Cross-Validation**: Use k-fold cross-validation for robust model evaluation
- **Performance Analysis**: Evaluate models using multiple metrics (R², RMSE, MAE)

## Methodology

### Data Processing Pipeline
1. **Data Loading**: Load 60,743 property records from Milwaukee area
2. **Data Cleaning**: Remove outliers, handle missing values, filter residential properties
3. **Feature Engineering**: Create derived features (Property_Age, Total_Bathrooms, Price_per_sqft)
4. **Feature Selection**: Select key predictors based on correlation analysis
5. **Data Splitting**: 80% training, 20% testing with random state 42
6. **Feature Scaling**: StandardScaler for numerical features

### Model Training
- **Linear Regression**: Baseline model for comparison
- **Random Forest**: Ensemble method with 100 estimators
- **Cross-Validation**: 5-fold CV for robust performance estimation

## Results

### Model Performance
- **Random Forest**: R² = 0.72, RMSE = $41,892, MAE = $29,847
- **Linear Regression**: R² = 0.65, RMSE = $45,234, MAE = $32,156

### Key Findings
- **Square Footage** is the most important predictor (correlation = 0.311)
- **Number of Bathrooms** has strong positive correlation (0.352)
- **Property Age** shows weak negative correlation (-0.083)
- **Random Forest** outperforms Linear Regression due to non-linear relationships

## Technical Contributions

### Data Analysis
- Comprehensive exploratory data analysis
- Correlation analysis and feature importance
- Data quality assessment and cleaning

### Model Development
- Feature engineering and selection
- Model training and evaluation
- Cross-validation for robust assessment

### Visualization
- Data distribution plots
- Model performance visualizations
- Feature importance analysis

## Project Structure

```
sales_price_predictor/
├── data/                    # Dataset files
├── scripts/                 # Analysis scripts
├── reports/                 # Analysis reports
├── visualizations/          # Generated plots
├── main.py                  # Main execution script
└── predict_demo.py         # Prediction demo
```

## Key Scripts

- **data_cleaning_v2.py**: Data preprocessing and cleaning
- **simple_eda.py**: Exploratory data analysis
- **feature_engineering.py**: Feature creation and selection
- **build_model.py**: Model training and evaluation
- **cross_validation_analysis.py**: Cross-validation analysis

## Future Enhancements

- Additional feature engineering
- Hyperparameter tuning
- Model interpretability analysis
- Deployment considerations

## Conclusion

This project successfully demonstrates the application of machine learning to real estate price prediction. The Random Forest model achieves good predictive performance, capturing non-linear relationships in the data. The analysis provides valuable insights into the factors influencing residential property prices in the Milwaukee area. 