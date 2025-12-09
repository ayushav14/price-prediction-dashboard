import streamlit as st
import pandas as pd
import numpy as np

from src.data_loader import download_stock_data
from src.preprocessing import scale_data, create_sequences, train_test_split_sequences
from src.classical_models import train_linear_regression, train_random_forest, train_xgboost
from src.ann_model import build_ann_model, train_ann
from src.rnn_lstm_model import build_lstm_model, build_gru_model, train_rnn
from src.evaluate import calculate_metrics, evaluate_model
from src.utils import inverse_transform, plot_predictions


st.title("📈 Price Prediction Dashboard")
st.write("Compare multiple ML & Deep Learning models for stock/crypto price prediction.")


# ------------------------- Inputs --------------------------------
ticker = st.text_input("Enter Ticker Symbol:", value="AAPL")
start_date = st.date_input("Start Date", value=pd.to_datetime("2020-01-01"))
end_date = st.date_input("End Date", value=pd.to_datetime("2024-01-01"))

model_choice = st.selectbox(
    "Choose Model",
    ["Linear Regression", "Random Forest", "XGBoost", "ANN", "LSTM", "GRU"]
)

sequence_length = st.slider("Sequence Length (LSTM/GRU)", min_value=30, max_value=200, value=60)


# ------------------------- Load Data --------------------------------
if st.button("Train Model"):

    st.subheader("📥 Downloading Data...")
    df = download_stock_data(ticker, str(start_date), str(end_date))

    if df.empty:
        st.error("No data found for this ticker!")
        st.stop()

    st.line_chart(df['close'])

    # ------------- Preprocessing ---------------
    scaler, scaled = scale_data(df)
    X, y = create_sequences(scaled, seq_length=sequence_length)
    X_train, X_test, y_train, y_test = train_test_split_sequences(X, y)

    # Classical models ko flatten data chahiye
    X_train_flat = X_train.reshape(X_train.shape[0], X_train.shape[1])
    X_test_flat = X_test.reshape(X_test.shape[0], X_test.shape[1])

    st.subheader("🔧 Training Model...")


    # --------------------- Model Selection --------------------------
    if model_choice == "Linear Regression":
        model = train_linear_regression(X_train_flat, y_train)
        preds = evaluate_model(model, X_test_flat, y_test, model_type="classical")

    elif model_choice == "Random Forest":
        model = train_random_forest(X_train_flat, y_train)
        preds = evaluate_model(model, X_test_flat, y_test, model_type="classical")

    elif model_choice == "XGBoost":
        model = train_xgboost(X_train_flat, y_train)
        preds = evaluate_model(model, X_test_flat, y_test, model_type="classical")

    elif model_choice == "ANN":
        model = build_ann_model(X_train_flat.shape[1])
        model, _ = train_ann(model, X_train_flat, y_train)
        preds = evaluate_model(model, X_test_flat, y_test, model_type="dl")

    elif model_choice == "LSTM":
        model = build_lstm_model((sequence_length, 1))
        model, _ = train_rnn(model, X_train, y_train)
        preds = evaluate_model(model, X_test, y_test, model_type="dl")

    elif model_choice == "GRU":
        model = build_gru_model((sequence_length, 1))
        model, _ = train_rnn(model, X_train, y_train)
        preds = evaluate_model(model, X_test, y_test, model_type="dl")



    # --------------------- Evaluation --------------------------
    st.subheader("📊 Evaluation Metrics")

    actual_prices = inverse_transform(scaler, y_test)
    predicted_prices = inverse_transform(scaler, preds)

    metrics = calculate_metrics(actual_prices, predicted_prices)

    st.write("### MSE:", metrics["MSE"])
    st.write("### RMSE:", metrics["RMSE"])
    st.write("### MAE:", metrics["MAE"])

    st.subheader("📉 Actual vs Predicted Chart")
    st.line_chart(
        pd.DataFrame({
            "Actual": actual_prices.flatten(),
            "Predicted": predicted_prices.flatten()
        })
    )

    st.success("Model training and prediction complete!")
