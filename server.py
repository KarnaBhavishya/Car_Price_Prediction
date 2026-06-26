import os
import joblib
import pandas as pd
import datetime
from flask import Flask, jsonify, request, send_from_directory

app = Flask(__name__, static_folder='.', static_url_path='')

# Load the trained model and config assets
model_path = 'cardata'
config_path = 'cardata_config.pkl'

if not os.path.exists(model_path) or not os.path.exists(config_path):
    raise FileNotFoundError("Model assets not found. Run train_model.py first.")

model = joblib.load(model_path)
config = joblib.load(config_path)

@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/api/options', methods=['GET'])
def get_options():
    return jsonify({
        'categories': config['categories'],
        'defaults': config['defaults'],
        'performance': config['performance']
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        # Extract inputs and apply default imputation
        present_price = float(data.get('Present_Price', config['defaults']['Present_Price']))
        kms_driven = float(data.get('Kms_Driven', config['defaults']['Kms_Driven']))
        fuel_type_str = data.get('Fuel_Type', config['defaults']['Fuel_Type'])
        seller_type_str = data.get('Seller_Type', config['defaults']['Seller_Type'])
        transmission_str = data.get('Transmission', config['defaults']['Transmission'])
        owner = int(data.get('Owner', config['defaults']['Owner']))
        year = int(data.get('Year', config['defaults']['Year']))
        
        # Preprocessing matching the model training
        # Calculate Age
        current_year = datetime.datetime.now().year
        age = current_year - year
        
        # Categorical mappings
        fuel_map = {'Petrol': 0, 'Diesel': 1, 'CNG': 2}
        seller_map = {'Dealer': 0, 'Individual': 1}
        trans_map = {'Manual': 0, 'Automatic': 1}
        
        fuel_type = fuel_map.get(fuel_type_str, 0)
        seller_type = seller_map.get(seller_type_str, 0)
        transmission = trans_map.get(transmission_str, 0)
        
        # Construct prediction feature row
        # Order must be: ['Present_Price', 'Kms_Driven', 'Fuel_Type', 'Seller_Type', 'Transmission', 'Owner', 'Age']
        features = pd.DataFrame([{
            'Present_Price': present_price,
            'Kms_Driven': kms_driven,
            'Fuel_Type': fuel_type,
            'Seller_Type': seller_type,
            'Transmission': transmission,
            'Owner': owner,
            'Age': age
        }])
        
        # Predict
        predicted_val = float(model.predict(features)[0])
        
        # Ensure predicted value is non-negative
        predicted_val = max(0.0, predicted_val)
        
        return jsonify({
            'success': True,
            'prediction': predicted_val,
            'formatted_inr': f"₹{predicted_val:.2f} Lakhs"
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

if __name__ == '__main__':
    print("Car Price Prediction Server (Ad4) starting at http://localhost:5001")
    app.run(host='0.0.0.0', port=5001, debug=True)
