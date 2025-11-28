import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

def evaluate_model(pipeline, X_test, y_test):
    # Predict
    y_pred = pipeline.predict(X_test)
    
    # Metrics
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))  # fixed for scikit-learn 1.7.2
    r2 = r2_score(y_test, y_pred)
    
    print(f"Test → MAE: {mae:.2f}, RMSE: {rmse:.2f}, R2: {r2:.3f}")
    
    # Residuals plot
    residuals = y_test.values - y_pred
    plt.figure(figsize=(8, 4))
    plt.scatter(y_test, residuals, alpha=0.6)
    plt.axhline(0, color='r', linestyle='--')
    plt.xlabel('Actual')
    plt.ylabel('Residuals')
    plt.title('Residuals Plot')
    plt.show()
    plt.savefig('figures/residuals_plot.png')
