# 🚗 AI Car Valuation Dashboard

An interactive, premium web-based machine learning application to predict the resale value of used cars. The valuation model is powered by a high-accuracy **XGBoost Regressor** trained on historical Indian car market data.

---

## 🌟 Key Features

- **XGBoost Inference Engine**: Instant valuations based on an optimized machine learning regressor with an $R^2$ score of **88.9%**.
- **Sleek Glassmorphic Dark UI**: A high-visibility interface styled with modern typography (`Outfit` and `Plus Jakarta Sans`) and smooth micro-animations.
- **Synced Range Slider Controls**: Dual-control numeric fields and range sliders synced together for intuitive inputs (Ex-Showroom Price and Kilometers Driven).
- **Fully Responsive Layout**: Seamless scaling across desktop, tablet, and mobile device screens.
- **Rupees formatting**: Predictions formatted in Indian Lakhs and full Rupees (INR) alongside a real-time approximate USD translation.

---

## 📂 Project Structure

```
Ad4/
├── cardata                    # Serialized final XGBoost model (joblib)
├── cardata.xls                # Comma-separated raw dataset containing vehicle features
├── cardata_config.pkl         # Config file storing default parameters & options categories
├── index.html                 # Premium glassmorphic valuation dashboard frontend
├── README.md                  # Project documentation and guide
├── server.py                  # Flask web server handling API endpoints and model inference
└── train_model.py             # Machine learning pipeline training & evaluation script
```

---

## ⚡ Installation & Setup

Ensure you have **Python 3.8+** installed on your system. 

1. **Install required dependencies**:
   ```bash
   pip install flask pandas scikit-learn xgboost joblib
   ```

2. **(Optional) Retrain the Machine Learning Model**:
   If you want to rebuild the model assets and update the configurations, run:
   ```bash
   python train_model.py
   ```
   This will train the models, compare their metrics, and overwrite the `cardata` and `cardata_config.pkl` files.

3. **Start the Web Application Server**:
   Launch the Flask server:
   ```bash
   python server.py
   ```
   The valuation dashboard will start running locally at **http://localhost:5001**.

---

## 📊 Model Performance Comparison

During the pipeline training, multiple machine learning regression algorithms are evaluated on a 20% test partition:

| Regressor Algorithm | $R^2$ Score | Mean Absolute Error (MAE) |
| :--- | :--- | :--- |
| **XGBoost (Active Model)** | **88.87%** | **₹0.82 Lakhs** |
| Gradient Boosting | 86.97% | ₹0.88 Lakhs |
| Random Forest | 75.18% | ₹1.07 Lakhs |
| Linear Regression | 67.91% | ₹1.60 Lakhs |

---

## 🛠️ Inputs & Specifications Used

The model calculates the valuation based on **7 features**:
1. **Original Ex-Showroom Price** (`Present_Price` in Lakhs INR)
2. **Kilometers Driven** (`Kms_Driven`)
3. **Year of Manufacture** (to calculate dynamic vehicle `Age` from the current calendar year)
4. **Fuel Type** (Petrol, Diesel, CNG)
5. **Transmission Type** (Manual, Automatic)
6. **Seller Type** (Dealer, Individual)
7. **Previous Owners** (0, 1, 3)
