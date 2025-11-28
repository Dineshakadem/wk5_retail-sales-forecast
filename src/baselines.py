import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def evaluate_baseline(y_true, y_pred, name="Baseline"):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))  # fixed for scikit-learn 1.7.2
    r2 = r2_score(y_true, y_pred)
    print(f"{name} → MAE: {mae:.2f}, RMSE: {rmse:.2f}, R2: {r2:.3f}")

def naive_baseline(df):
    """
    Naive baseline using t-1 (previous day) values for forecasting
    """
    y_true = df['venda'][1:]
    y_pred = df['venda'][:-1].values
    evaluate_baseline(y_true, y_pred, 'Naive t-1')

def lag7_baseline(df):
    """
    Baseline using 7-day lag
    """
    y_true = df['venda'][7:]
    y_pred = df['venda'][:-7].values
    evaluate_baseline(y_true, y_pred, 'Lag-7')
