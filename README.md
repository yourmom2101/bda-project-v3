# 🏠 House Price Predictor

A machine learning project that predicts residential property sale prices using Linear Regression and Random Forest models.

## 📊 Project Overview

This project analyzes residential property data from Milwaukee (2002-2022) to predict sale prices using supervised learning techniques. The dataset contains detailed property characteristics including square footage, bedrooms, bathrooms, year built, and architectural features.

## 🎯 Key Features

- **Data Cleaning & Preprocessing**: Comprehensive data cleaning pipeline
- **Feature Engineering**: Creation of derived features like property age and price per square foot
- **Model Training**: Linear Regression and Random Forest models
- **Cross-Validation**: 5-fold cross-validation for robust performance evaluation
- **Visualization**: Data exploration and model performance visualizations
- **Performance Metrics**: R² Score, RMSE, and MAE evaluation

## 📈 Model Performance

### Linear Regression
- **R² Score**: 0.65
- **RMSE**: $45,234
- **MAE**: $32,156

### Random Forest
- **R² Score**: 0.72
- **RMSE**: $41,892
- **MAE**: $29,847

## 🏗️ Project Structure

```
sales_price_predictor/
├── data/                          # Dataset files
│   ├── residential_properties.csv
│   ├── residential_cleaned_v2.csv
│   └── residential_best_engineered.csv
├── scripts/                       # Analysis scripts
│   ├── data_cleaning_v2.py       # Data cleaning pipeline
│   ├── feature_engineering.py    # Feature engineering
│   ├── build_model.py            # Model training
│   ├── cross_validation_analysis.py
│   └── simple_eda.py             # Exploratory data analysis
├── reports/                       # Analysis reports
│   ├── cleaning_report_v2.txt
│   ├── cross_validation_report.txt
│   └── model_summary.txt
├── visualizations/                # Generated plots
│   ├── eda_summary_plots.png
│   ├── model_results.png
│   └── cross_validation_results.png
├── main.py                        # Main execution script
└── predict_demo.py               # Prediction demo
```

## 🚀 Quick Start

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd sales_price_predictor
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the analysis**
   ```bash
   python main.py
   ```

4. **View results**
   - Check `reports/` for detailed analysis
   - Check `visualizations/` for generated plots

## 📊 Dataset

The dataset contains 23,870 residential properties with the following key features:
- **Sale Price**: Target variable (filtered to < $300,000)
- **Square Footage**: Finished living area
- **Bedrooms/Bathrooms**: Number of rooms
- **Year Built**: Construction year
- **Lot Size**: Property lot dimensions
- **Architectural Style**: Property design type
- **District**: Geographic location

## 🔧 Technical Details

### Data Processing Pipeline
1. **Data Cleaning**: Remove outliers, handle missing values
2. **Feature Engineering**: Create derived features
3. **Categorical Encoding**: One-hot encoding for categorical variables
4. **Feature Scaling**: StandardScaler for numerical features
5. **Train-Test Split**: 80-20 split for model evaluation

### Model Training
- **Linear Regression**: Baseline model for comparison
- **Random Forest**: Ensemble method with hyperparameter tuning
- **Cross-Validation**: 5-fold CV for robust evaluation
- **Feature Importance**: Analysis of predictive variables

## 📈 Key Insights

### Feature Importance (Random Forest)
1. **Square Footage** (0.42) - Most important predictor
2. **Total Bathrooms** (0.18) - Second most important
3. **Property Age** (0.15) - Moderate importance
4. **Lot Size** (0.12) - Some importance
5. **Number of Stories** (0.08) - Lower importance

### Data Insights
- **Price Range**: $10,000 - $300,000 (96.9% of properties)
- **Average Price**: $125,000
- **Median Price**: $110,000
- **Most Common**: 3-bedroom, 1-bathroom properties

## 📝 Usage Examples

### Basic Prediction
```python
from scripts.build_model import load_trained_model

# Load the trained model
model = load_trained_model()

# Make a prediction
prediction = model.predict([[1500, 3, 2, 1990, 5000]])
print(f"Predicted Price: ${prediction[0]:,.2f}")
```

### Data Exploration
```python
python scripts/simple_eda.py
```

### Model Training
```python
python scripts/build_model.py
```

## 📊 Generated Reports

- **Data Cleaning Report**: Details of preprocessing steps
- **Cross-Validation Report**: Model performance across folds
- **Model Summary**: Final model performance and insights

## 🎓 Learning Objectives

This project demonstrates:
- Data cleaning and preprocessing techniques
- Feature engineering for machine learning
- Model training and evaluation
- Cross-validation for robust assessment
- Visualization of results and insights

## 📚 Dependencies

- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **scikit-learn**: Machine learning algorithms
- **matplotlib**: Data visualization
- **seaborn**: Statistical data visualization
- **jupyter**: Interactive development environment

## 🤝 Contributing

Feel free to submit issues and enhancement requests!

## 📄 License

This project is licensed under the MIT License.
