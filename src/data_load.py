import pandas as pd
import os

def load_data(filepath):
    """
    Load CSV and clean data
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"{filepath} not found!")

    df = pd.read_csv(filepath)

    print("Columns in CSV:", df.columns.tolist())

    # Convert DateTime column
    df['DateTime'] = pd.to_datetime(df['data'], errors='coerce', dayfirst=True)

    df = df.dropna(subset=['DateTime'])

    # Convert numeric columns
    for col in ['venda', 'estoque', 'preco']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df = df.dropna().reset_index(drop=True)
    print("Data loaded. Sample:\n", df.head())
    return df
