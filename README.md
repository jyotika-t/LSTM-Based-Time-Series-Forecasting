# LSTM-Based Time Series Forecasting of Stock Prices

##  Project Overview
This project implements an advanced univariate Long Short-Term Memory (LSTM) neural
network to forecast daily stock closing prices using historical market data.
The goal is to build a realistic, production-style time-series forecasting pipeline
using real-world financial data.

The project uses the **World Stock Prices – Daily Updating** dataset and focuses on
predicting the **Close price** of a selected stock while preserving time-series
integrity.

---

##  Technologies Used
- Python 3.x
- TensorFlow / Keras
- Pandas, NumPy
- Scikit-learn
- Matplotlib

---

##  Dataset
- **Source:** Kaggle – World Stock Prices (Daily Updating)
- **Features Available:** Date, Open, High, Low, Close, Volume, Ticker
- **Approach:**  
  - Filtered a single high-liquidity stock (e.g., AAPL)
  - Used only the `Close` price for univariate forecasting
  - Sorted data chronologically to avoid data leakage

---

##  Methodology
1. Load and preprocess stock price data
2. Handle missing values and scale target variable
3. Create sliding window sequences for time-series learning
4. Perform time-based train-test split (80/20)
5. Train a stacked LSTM model with dropout regularization
6. Apply EarlyStopping and ReduceLROnPlateau callbacks
7. Evaluate model using multiple regression metrics
8. Visualize predictions vs actual prices

---

##  Model Architecture
- Two stacked LSTM layers
- Dropout regularization to prevent overfitting
- Dense layers for final price prediction
- Optimizer: Adam
- Loss Function: Mean Squared Error (MSE)

---

##  Evaluation Metrics
The model is evaluated using industry-accepted regression metrics:

- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)
- R² Score (Explained Variance)
- MAPE (Percentage Error)

---

##  Visualizations
- Stock price trend over time
- Training vs validation loss
- Actual vs predicted stock prices

---

##  How to Run the Project

### 1. Install dependencies
```bash
pip install -r requirements.txt

### 2. Launch Jupyter Notebook

### 3. Run all cells in order