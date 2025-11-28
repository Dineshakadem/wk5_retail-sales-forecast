Retail Sales Forecasting with Neural Networks

Predict and analyze retail sales using time series data and machine learning models.

Project Overview

This project demonstrates a time series forecasting pipeline for retail sales data. The main objectives are:

Load and preprocess retail sales data

Perform Exploratory Data Analysis (EDA) and visualize trends

Create features for time series forecasting (e.g., day-of-week, lag features)

Evaluate baseline models (Naive t-1, Lag-7, Linear Regression)

Train and evaluate a neural network (MLP - Multi-Layer Perceptron)

Save trained models and processed features for later use

Dataset

We use a mock retail sales dataset from Kaggle:

Dataset name: Retail Sales Forecasting

dataset link : https://www.kaggle.com/datasets/tevecsystems/retail-sales-forecasting&select=mock_kaggle.csv

File used: mock_kaggle.csv

Columns:

Column	Description
data	Date of sales
venda	Units sold
estoque	Stock available
preco	Price per unit
Folder Structure
retail-sales-forecast/
├─ data/
│  ├─ raw/
│  │  └─ mock_kaggle.csv
│  └─ processed/
│     └─ processed_features.csv
├─ figures/
│  └─ (EDA plots saved here)
├─ models/
│  └─ mlp_pipeline.pkl
├─ src/
│  ├─ main.py
│  ├─ data_load.py
│  ├─ eda.py
│  ├─ features.py
│  ├─ baselines.py
│  ├─ evaluate.py
│  └─ ...
└─ README.md

Installation

Create a virtual environment and install dependencies:

python -m venv .venv
# Activate the virtual environment
# Windows
.venv\Scripts\activate
# Linux / Mac
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt


Dependencies include:

pandas

numpy

matplotlib

seaborn

scikit-learn

Running the Project
python src/main.py


Steps performed by the script:

Load the raw data from data/raw/mock_kaggle.csv

Perform EDA and save plots to figures/

Generate processed features and save to data/processed/processed_features.csv

Evaluate baseline models: Naive t-1, Lag-7, Linear Regression

Train a neural network (MLP) and save the trained pipeline to models/mlp_pipeline.pkl

Evaluate the trained model on the test set and display metrics

Example Results

Baseline metrics (example):

Model	MAE	RMSE	R²
Naive t-1	89.06	118.87	-0.917
Lag-7	74.30	103.57	-0.456
MLP	91.62	126.50	-0.462

Negative R² values indicate the model currently underperforms compared to predicting the mean. Improvements may include additional feature engineering or hyperparameter tuning.

Notes

Ensure mock_kaggle.csv is placed in data/raw/.

Processed features are automatically saved to data/processed/processed_features.csv.

EDA plots are saved in figures/.

The trained MLP pipeline is saved in models/mlp_pipeline.pkl.

The pipeline and models can be reused for future forecasting tasks without retraining.
