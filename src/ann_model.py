import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout


def build_ann_model(input_shape):
    """
    Create a simple but effective ANN model for price prediction.
    """
    model = Sequential([
        Dense(128, activation='relu', input_shape=(input_shape,)),
        Dropout(0.2),

        Dense(64, activation='relu'),
        Dropout(0.2),

        Dense(32, activation='relu'),

        Dense(1)  # Output layer
    ])

    model.compile(
        optimizer='adam',
        loss='mean_squared_error'
    )

    return model


def train_ann(model, X_train, y_train, epochs=30, batch_size=32):
    """
    Train the ANN model.
    """
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        verbose=1
    )
    return model, history
