import pandas as pd
import datetime
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn import metrics

def train_and_save():
    print("Starting ML Pipeline training for Ad4 dataset...")
    
    # 1. Load the dataset
    data_path = 'cardata.xls'
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")
        
    print(f"Loading data from {data_path}...")
    data = pd.read_csv(data_path)
    print(f"Original shape: {data.shape}")
    
    # 2. Data Preprocessing
    # Calculate Age
    current_year = datetime.datetime.now().year
    data['Age'] = current_year - data['Year']
    data.drop('Year', axis=1, inplace=True)
    
    # Outlier Removal
    data = data[~((data['Selling_Price'] >= 33.0) & (data['Selling_Price'] <= 35.0))]
    print(f"Shape after outlier removal: {data.shape}")
    
    # Encoding Categorical Columns
    data['Fuel_Type'] = data['Fuel_Type'].map({'Petrol': 0, 'Diesel': 1, 'CNG': 2})
    data['Seller_Type'] = data['Seller_Type'].map({'Dealer': 0, 'Individual': 1})
    data['Transmission'] = data['Transmission'].map({'Manual': 0, 'Automatic': 1})
    
    # Define Features and Target
    X = data.drop(['Car_Name', 'Selling_Price'], axis=1)
    y = data['Selling_Price']
    
    # Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
    
    # Train Models
    lr = LinearRegression()
    rf = RandomForestRegressor(random_state=42)
    gbr = GradientBoostingRegressor(random_state=42)
    xgb = XGBRegressor()
    
    models = {
        'Linear Regression': lr,
        'Random Forest': rf,
        'Gradient Boosting': gbr,
        'XGBoost': xgb
    }
    
    performance = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        r2 = metrics.r2_score(y_test, pred)
        mae = metrics.mean_absolute_error(y_test, pred)
        performance.append({
            'Model': name,
            'R2_Score': float(r2),
            'MAE': float(mae)
        })
        print(f"{name} -> R2 Score: {r2:.4f}, MAE: {mae:.4f} Lakhs")
        
    # Train final model on entire dataset
    print("Training final XGBoost model on all data...")
    final_model = XGBRegressor()
    final_model.fit(X, y)
    
    # Save the model
    joblib.dump(final_model, 'cardata')
    print("Successfully saved model to 'cardata'")
    
    # Save categories and unique values for dashboard configuration
    categories = {
        'Car_Name': sorted(data['Car_Name'].unique().tolist()) if 'Car_Name' in data.columns else [],
        'Fuel_Type': ['Petrol', 'Diesel', 'CNG'],
        'Seller_Type': ['Dealer', 'Individual'],
        'Transmission': ['Manual', 'Automatic'],
        'Owner': sorted(data['Owner'].unique().tolist()),
        'Years': sorted([current_year - age for age in data['Age'].unique().tolist()], reverse=True)
    }
    
    config = {
        'categories': categories,
        'performance': performance,
        'defaults': {
            'Present_Price': float(data['Present_Price'].median()),
            'Kms_Driven': int(data['Kms_Driven'].median()),
            'Fuel_Type': 'Petrol',
            'Seller_Type': 'Dealer',
            'Transmission': 'Manual',
            'Owner': 0,
            'Year': int(current_year - data['Age'].median())
        }
    }
    
    joblib.dump(config, 'cardata_config.pkl')
    print("Successfully saved dashboard configuration assets to 'cardata_config.pkl'")

if __name__ == '__main__':
    train_and_save()
