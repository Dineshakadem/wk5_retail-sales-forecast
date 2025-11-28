# src/preprocessing.py
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPRegressor
import pandas as pd

def build_pipeline(df):
    """
    Preprocess features and create MLP pipeline
    """
    X = df.drop(['venda', 'DateTime'], axis=1)
    y = df['venda']

    # Time-based split
    train_size = int(0.7 * len(df))
    val_size = int(0.15 * len(df))

    X_train = X.iloc[:train_size]
    y_train = y.iloc[:train_size]
    X_val = X.iloc[train_size:train_size+val_size]
    y_val = y.iloc[train_size:train_size+val_size]
    X_test = X.iloc[train_size+val_size:]
    y_test = y.iloc[train_size+val_size:]

    # Preprocessing pipeline
    numeric_features = X.select_dtypes(include=['int64','float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object']).columns.tolist()

    preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

    mlp = MLPRegressor(hidden_layer_sizes=(50,50), alpha=0.0001, max_iter=500, random_state=42)

    pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                               ('regressor', mlp)])

    # Combine train + val for fitting
    X_train_full = pd.concat([X_train, X_val])
    y_train_full = pd.concat([y_train, y_val])

    return pipeline, X_train_full, X_test, y_train_full, y_test
