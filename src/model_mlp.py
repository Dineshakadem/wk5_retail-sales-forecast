from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV

def train_mlp(df, feature_cols, target_col='venda'):
    X = df[feature_cols]
    y = df[target_col]

    numeric_features = X.columns.tolist()
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_features)
    ])

    pipeline = Pipeline([
        ('prep', preprocessor),
        ('mlp', MLPRegressor(random_state=42, max_iter=500, early_stopping=True))
    ])

    param_grid = {
        'mlp__hidden_layer_sizes': [(50,), (50,50)],
        'mlp__alpha': [0.0001, 0.001],
        'mlp__learning_rate_init': [0.001, 0.01],
        'mlp__max_iter': [500]
    }

    tscv = TimeSeriesSplit(n_splits=5)
    gsearch = GridSearchCV(pipeline, param_grid, cv=tscv, scoring='neg_mean_absolute_error')
    gsearch.fit(X, y)

    print("Best MLP parameters:", gsearch.best_params_)
    best_pipeline = gsearch.best_estimator_

    # Save pipeline
    import joblib, os
    os.makedirs('models', exist_ok=True)
    joblib.dump(best_pipeline, 'models/mlp_pipeline.pkl')
    print("Trained MLP pipeline saved in 'models/mlp_pipeline.pkl'")

    return best_pipeline
