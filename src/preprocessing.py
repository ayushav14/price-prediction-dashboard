import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def scale_data(df: pd.DataFrame):
    """
    Scale the close price using MinMaxScaler.
    Returns scaler and scaled array.
    """
    scaler = MinMaxScaler(feature_range=(0,1))
    scaled = scaler.fit_transform(df[['close']])
    return scaler, scaled

def create_sequences(data, seq_length: int = 60):
    """
    Create sequence for LSTM/RNN/ANN
    Example: Using last 60 prices to predict next price.
    """
    X, y = [],[]
    for i in range(seq_length, len(data)):
        X.append(data[i - seq_length:i])
        y.append(data[i])
    return np.array(X), np.array(y)

def train_test_split_sequences(X, y, split_ratio = 0.8):
    """
    Split dataset into train/test based on ratio.
    """
    split_idx = int(len(X) * split_ratio)
    return X[:split_idx], X[split_idx:], y[:split_idx], y[split_idx:]
