import numpy as np
import matplotlib.pyplot as plt
import joblib


def inverse_transform(scaler, scaled_data):
    """
    Convert normalized values back to original price scale.
    """
    scaled_data = np.array(scaled_data).reshape(-1, 1)
    return scaler.inverse_transform(scaled_data)


def plot_predictions(actual, predicted, title="Price Prediction"):
    """
    Plot actual vs predicted values.
    """
    plt.figure(figsize=(10, 5))
    plt.plot(actual, label="Actual Price", linewidth=2)
    plt.plot(predicted, label="Predicted Price", linewidth=2)
    plt.title(title)
    plt.xlabel("Time")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True)
    plt.show()


def save_model(model, path):
    """
    Save ML or DL model.
    """
    if hasattr(model, "save"):   # Deep learning model
        model.save(path)
    else:                        # Classical model
        joblib.dump(model, path)


def load_model(path, model_type="classical"):
    """
    Load ML or DL model.
    """
    if model_type == "dl":
        from tensorflow.keras.models import load_model
        return load_model(path)
    else:
        return joblib.load(path)
