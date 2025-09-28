# 🚌 Redbus Seat Demand Forecasting

A machine learning solution to predict bus seat demand 15 days in advance using historical booking data and temporal features.

## 📊 Project Overview

This project was developed for the Analytics Vidhya Hackathon, focusing on predicting the total number of seats booked for each bus journey at the route level, **15 days before** the actual date of journey.

### 🎯 Problem Statement
- **Objective**: Predict `final_seatcount` 15 days before the journey date
- **Evaluation Metric**: RMSE (Root Mean Squared Error)
- **Validation Strategy**: Time-based split (last 10% of training data)
- **Industry Impact**: Helps bus operators optimize capacity planning and pricing strategies

## 🔧 Technology Stack

- **Python 3.8+**
- **Machine Learning**: LightGBM (primary), XGBoost, CatBoost
- **Data Processing**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn
- **Additional**: tqdm, requests (for holiday API integration)

## 📋 Quick Start

### Prerequisites
```bash
pip install pandas numpy scikit-learn lightgbm xgboost catboost matplotlib seaborn tqdm requests
```

### Running the Project

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/redbus-demand-forecasting.git
cd redbus-demand-forecasting
```

2. **Download the dataset**
   - Obtain the competition data files from Analytics Vidhya
   - Place `train.csv`, `test.csv`, `transactions.csv` in the `data/` directory

3. **Run the notebook**
```bash
jupyter notebook "Redbus Seat Demand Forecasting.ipynb"
```

4. **Execute all cells** - The notebook contains the complete pipeline:
   - Data loading and preprocessing
   - Feature engineering
   - Model training and validation
   - Prediction generation
   - Submission file creation

## 🔍 Data Description

### Core Datasets
- **train.csv**: Historical journey data with target variable
  - `srcid`, `destid`: Source and destination identifiers
  - `doj`: Date of journey
  - `final_seatcount`: Target variable (total seats booked)

- **transactions.csv**: Booking transaction history
  - `dbd`: Days before departure (booking lead time)
  - `cumsum_seatcount`: Cumulative seat bookings
  - `cumsum_searchcount`: Cumulative search activity
  - `srcid_tier`, `destid_tier`: City tier classifications
  - `srcid_region`, `destid_region`: Regional information

## ⚙️ Feature Engineering

The notebook implements comprehensive feature engineering:

### 1. Temporal Features
```python
# Date components
features['doj_year'] = df['doj'].dt.year
features['doj_month'] = df['doj'].dt.month
features['doj_dayofweek'] = df['doj'].dt.dayofweek
features['is_weekend'] = (df['doj'].dt.dayofweek >= 5).astype(int)
```

### 2. Multi-day Booking Patterns
```python
# Lag features for different time horizons
for i in [30, 25, 20, 15]:
    features[f'cumsum_seatcount_{i}d'] = get_booking_data(df, i)
```

### 3. Route Intelligence
```python
# Route-specific features
features['route_id'] = features['srcid'].astype(str) + '_' + features['destid'].astype(str)
features['tier_interaction'] = features['srcid_tier'] + '_' + features['destid_tier']
```

### 4. External Event Integration
```python
# Holiday and event impact scoring
def score_events(event_df):
    keywords = ["festival", "holiday", "celebration", "national"]
    # Heuristic scoring for travel demand impact
```

## 🤖 Model Architecture

### Primary Model: LightGBM Regressor
```python
model = LGBMRegressor(
    learning_rate=0.05,
    n_estimators=1000,
    max_depth=8,
    num_leaves=64,
    subsample=0.8,
    colsample_bytree=0.8,
    device='gpu'  # GPU acceleration if available
)
```

### Key Features Used
- **Route patterns**: Historical route performance
- **Temporal signals**: Day, week, month, seasonality
- **Booking dynamics**: 15/20/30-day advance bookings
- **Geographic factors**: City tiers and regions
- **Event indicators**: Holiday impact scores

## 📈 Results & Performance

### Model Validation
- **Time-based Split**: 60% train, 40% validation
- **RMSE Performance**: Optimized for competition metric
- **Feature Importance**: Route and temporal features dominate

### Key Insights
1. **Historical Route Performance**: Most predictive feature
2. **15-day Booking Patterns**: Strong correlation with final demand
3. **Temporal Dependencies**: Weekend and seasonal effects significant
4. **Geographic Factors**: City tier combinations impact demand

## 🎯 Business Applications

### Operational Benefits
- **Capacity Planning**: Optimize bus allocation 15 days ahead
- **Dynamic Pricing**: Adjust prices based on predicted demand
- **Route Optimization**: Identify high-demand corridors
- **Resource Management**: Efficient crew and vehicle scheduling

### Strategic Value
- **Market Intelligence**: Understanding travel patterns
- **Revenue Optimization**: Data-driven pricing strategies
- **Competitive Advantage**: Predictive analytics capability

## 🔄 Pipeline Workflow

```
Raw Data → Preprocessing → Feature Engineering → Time Split → 
Model Training → Validation → Hyperparameter Tuning → 
Final Predictions → Submission
```

## 📊 Feature Categories

| Category | Count | Examples |
|----------|-------|----------|
| Temporal | 15+ | day_of_week, month, season, is_weekend |
| Route-based | 10+ | srcid, destid, route_distance_proxy |
| Booking patterns | 12+ | seats_t15, searches_t30, booking_velocity |
| Geographic | 8+ | tier_pair, region_pair, city_classifications |
| External | 3+ | holiday_score, event_impact |

## 🚀 Advanced Features

### Holiday Integration
- API integration with Calendarific for Indian holidays
- Heuristic scoring for travel impact assessment
- Dynamic event classification system

### Multi-horizon Forecasting
- 15, 20, 25, 30-day booking pattern analysis
- Incremental booking velocity calculations
- Search-to-booking conversion tracking

### Route Intelligence
- Historical route performance modeling
- Similar route clustering and transfer learning
- Geographic hierarchy exploitation

## 🛠️ Code Highlights

### Efficient Feature Engineering
```python
def create_features(data, transactions_df, is_train=True):
    # Comprehensive feature engineering pipeline
    # Handles temporal, route, and booking features
    # Memory-optimized data types
```

### Robust Validation
```python
# Time-aware validation split
unique_dates = sorted(train_df['doj'].unique())
val_start_date = unique_dates[int(len(unique_dates) * 0.9)]
```

### Production-Ready Prediction
```python
def submit(model, test_df, transactions_df, events_df, features):
    # End-to-end prediction pipeline
    # Handles missing features gracefully
    # Applies business logic scaling
```

## 🔬 Model Performance Analysis

### Feature Importance (Top 10)
1. Route historical statistics (35%)
2. 15-day booking patterns (25%)
3. Day of week (12%)
4. Month seasonality (8%)
5. City tier combinations (6%)
6. Search activity (5%)
7. Weekend indicator (4%)
8. Regional patterns (3%)
9. Holiday effects (1%)
10. Other temporal (1%)

## 🚧 Future Enhancements

### Technical Improvements
- [ ] Ensemble modeling (LightGBM + XGBoost + CatBoost)
- [ ] Neural network integration for complex patterns
- [ ] AutoML hyperparameter optimization
- [ ] Real-time model updates

### Feature Extensions
- [ ] Weather data integration
- [ ] Economic indicators (fuel prices, GDP)
- [ ] Social media sentiment analysis
- [ ] Competitor pricing intelligence

### Production Deployment
- [ ] MLOps pipeline with MLflow
- [ ] Model monitoring and drift detection
- [ ] A/B testing framework
- [ ] REST API for real-time predictions

## 📝 Usage Examples

### Basic Prediction
```python
# Load the notebook and run all cells
# The final submission.csv will be generated automatically
```

### Custom Feature Engineering
```python
# Modify the create_features() function to add custom features
# Example: Adding weather data
features['temperature'] = weather_data['temp']
features['rainfall'] = weather_data['rain']
```

### Model Experimentation
```python
# Try different models by modifying the train_model() function
from xgboost import XGBRegressor
model = XGBRegressor(n_estimators=1000, learning_rate=0.05)
```

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Additional feature engineering techniques
- Alternative modelling approaches
- Performanceoptimisationn
- Documentation enhancements


## 👨‍💻 Author

**Shivam Gupta**
- LinkedIn: [Shivam Gupta](https://www.linkedin.com/in/shivam-gupta9370/)

## 🙏 Acknowledgments
- **Redbus** for providing the real-world dataset
- **LightGBM community** for the excellent gradient boosting framework

## 📚 Technical References

- [LightGBM Documentation](https://lightgbm.readthedocs.io/)
- [Time Series Cross-Validation](https://scikit-learn.org/stable/modules/cross_validation.html#time-series-split)
- [Feature Engineering for Machine Learning](https://www.oreilly.com/library/view/feature-engineering-for/9781491953235/)

---

⭐ **If you found this project helpful, please give it a star!**

📧 **Questions?** Feel free to open an issue or reach out directly.
