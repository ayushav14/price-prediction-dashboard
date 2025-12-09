import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error


def calculate_metrics(actual, predicted):
    """
    Calculate MSE, RMSE, MAE for model evaluation.
    Returns a dictionary of results.
    """
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(actual, predicted)

    return {
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae
    }


def evaluate_model(model, X_test, y_test, model_type="classical"):
    """
    Handles both classical models and deep learning models
    model_type = 'classical' or 'dl'
    """
    # For classical ML models
    if model_type == "classical":
        preds = model.predict(X_test)

    # For ANN, LSTM, GRU models
    else:
        preds = model.predict(X_test)
        preds = preds.reshape(-1)

    return preds
