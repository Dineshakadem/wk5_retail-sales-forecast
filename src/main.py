import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPRegressor
from baselines import naive_baseline, lag7_baseline
from evaluate import evaluate_model
from features import create_features
from eda import perform_eda

# Paths
RAW_DATA_PATH = 'data/raw/mock_kaggle.csv'
PROCESSED_PATH = 'data/processed/processed_features.csv'
FIGURES_PATH = 'figures'
MODELS_PATH = 'models'

os.makedirs(FIGURES_PATH, exist_ok=True)
os.makedirs(MODELS_PATH, exist_ok=True)
os.makedirs('data/processed', exist_ok=True)

# Load data
def load_data(filepath):
    df = pd.read_csv(filepath)
    print(f"Columns in CSV: {list(df.columns)}")
    
    # Rename 'data' to 'DateTime' if exists
    if 'data' in df.columns:
        df = df.rename(columns={'data': 'DateTime'})
    
    # Convert to datetime
    df['DateTime'] = pd.to_datetime(df['DateTime'], errors='coerce', dayfirst=True)
    print("Data loaded. Sample:")
    print(df.head())
    return df

df = load_data(RAW_DATA_PATH)

# Perform EDA
perform_eda(df, FIGURES_PATH)

# Create features
df = create_features(df)
df.to_csv(PROCESSED_PATH, index=False)
print(f"Processed features saved to {PROCESSED_PATH}")

# Baselines
naive_baseline(df)
lag7_baseline(df)

# Prepare features for model
feature_cols = ['estoque', 'preco', 'day_of_week', 'month']
X = df[feature_cols]
y = df['venda']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# MLP pipeline
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('mlp', MLPRegressor(hidden_layer_sizes=(50,),
                         max_iter=500,
                         learning_rate_init=0.001,
                         alpha=0.001,
                         random_state=42))
])

pipeline.fit(X_train, y_train)
print("Trained MLP pipeline saved in 'models/mlp_pipeline.pkl'")

# Save pipeline
import joblib
joblib.dump(pipeline, os.path.join(MODELS_PATH, 'mlp_pipeline.pkl'))

# Evaluate model
evaluate_model(pipeline, X_test, y_test)
