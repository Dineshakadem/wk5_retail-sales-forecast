def create_features(df):
    """
    Create calendar, lag, and rolling features
    """
    df = df.sort_values('DateTime').reset_index(drop=True)

    # Calendar features
    df['day_of_week'] = df['DateTime'].dt.dayofweek
    df['month'] = df['DateTime'].dt.month
    df['week_of_year'] = df['DateTime'].dt.isocalendar().week

    # Lag features
    df['lag_1'] = df['venda'].shift(1)
    df['lag_7'] = df['venda'].shift(7)

    # Rolling features
    df['roll_mean_7'] = df['venda'].shift(1).rolling(7).mean()
    df['roll_std_7'] = df['venda'].shift(1).rolling(7).std()

    df = df.dropna().reset_index(drop=True)

    # Save processed features
    import os
    os.makedirs('data/processed', exist_ok=True)
    df.to_csv('data/processed/processed_features.csv', index=False)

    print("Processed features saved to data/processed/processed_features.csv")
    return df
