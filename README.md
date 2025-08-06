# Sales Price Predictor

A machine learning project that predicts residential property sale prices using various features including square footage, location, property age, and more.

## 📊 Project Overview

This project analyzes residential property data and builds predictive models to estimate sale prices. The analysis includes comprehensive data exploration, cleaning, and machine learning model development.

## 🎯 Key Features

- **Data Exploration**: Comprehensive EDA with visualizations
- **Data Cleaning**: Automated cleaning pipeline for residential properties
- **Feature Engineering**: Selection of optimal features based on correlation analysis
- **Machine Learning Models**: 
  - Linear Regression
  - Random Forest Regressor
- **Model Evaluation**: Performance metrics and visualizations
- **Feature Importance Analysis**: Understanding key predictors

## 📈 Model Performance

| Model | R² Score | RMSE | MAE |
|-------|----------|------|-----|
| Linear Regression | 0.3577 | $72,505 | - |
| **Random Forest** | **0.7872** | **$41,732** | - |

**Best Model**: Random Forest with 78.7% variance explained

## 🔍 Feature Importance (Random Forest)

1. **Fin_sqft**: 38.8% (Finished square footage)
2. **District**: 23.3% (Geographic location)
3. **Lotsize**: 12.2% (Lot size)
4. **Property_Age**: 11.1% (Age of property)
5. **Total_Bathrooms**: 10.2% (Number of bathrooms)
6. **Sale_Year**: 4.4% (Year of sale)

## 📁 Project Structure

```
sales_price_predictor/
├── README.md                    # This file
├── build_model.py              # Main model building script
├── data_cleaning_v2.py         # Data cleaning pipeline
├── eda_analysis.py             # Exploratory data analysis
├── filter_residential.py       # Filter residential properties
├── residential_properties.csv  # Original dataset
├── residential_cleaned_v2.csv  # Cleaned dataset
├── model_results.png           # Model performance visualizations
├── model_summary.txt           # Model performance summary
├── eda_summary_plots.png       # EDA visualizations
├── price_analysis.png          # Price analysis plots
└── requirements.txt            # Python dependencies
```

## 🚀 Getting Started

### Prerequisites

- Python 3.7+
- Required packages (see requirements.txt)

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd sales_price_predictor
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the analysis:
```bash
# Data cleaning
python data_cleaning_v2.py

# Exploratory data analysis
python eda_analysis.py

# Build and evaluate models
python build_model.py
```

## 📊 Data Processing Pipeline

1. **Data Loading**: Load residential property data
2. **Data Cleaning**: 
   - Remove outliers
   - Handle missing values
   - Filter residential properties
3. **Feature Engineering**: Select optimal features based on correlation
4. **Model Training**: Train Linear Regression and Random Forest models
5. **Model Evaluation**: Compare performance and generate visualizations

## 🔧 Technical Details

- **Data Split**: 80% training, 20% testing
- **Cross-validation**: Random state 42 for reproducibility
- **Feature Scaling**: StandardScaler applied after train-test split
- **Model Selection**: Random Forest outperforms Linear Regression

## 📈 Key Insights

- **Finished square footage** is the strongest predictor of sale price
- **Geographic location (District)** significantly impacts property values
- **Random Forest** captures non-linear relationships better than Linear Regression
- Model achieves **78.7% R² score** on test data

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📧 Contact

For questions or suggestions, please open an issue on GitHub.

---

**Note**: This project is for educational and research purposes. Model predictions should not be used as the sole basis for real estate decisions. # bda-project-v3
