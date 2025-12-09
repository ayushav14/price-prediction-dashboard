# 📈 Price Prediction Dashboard

A full-featured machine learning & deep learning dashboard for predicting stock/crypto prices using multiple algorithms including:

* Linear Regression
* Random Forest Regressor
* Artificial Neural Network (ANN)
* Recurrent Neural Network (RNN)
* Long Short-Term Memory (LSTM)

Built using **Python, Streamlit, TensorFlow, Scikit-Learn, yFinance**, and more.

---

##  Features

* Fetch real-time stock/crypto data using **yFinance**
* Multiple machine learning & deep learning models
* Automatic preprocessing (scaling, sequence creation, splitting)
* Graphs for actual vs predicted prices
* Train/Test performance comparison
* Clean Streamlit UI dashboard
* Modular project structure for scalability

---

##  Project Structure

```
price-prediction-dashboard/
│
├── dashboard.py               # Streamlit dashboard
├── requirements.txt           # Dependencies
├── README.md                  # Documentation
│
├── src/                       # All ML/DL code
│   ├── data_loader.py         # Fetch data from yFinance
│   ├── preprocessing.py       # Scaling, sequences
│   ├── classical_models.py    # Linear Regression, RF
│   ├── ann_model.py           # ANN Model
│   ├── rnn_lstm_model.py      # LSTM/GRU Models
│   ├── evaluate.py            # Accuracy metrics
│   └── utils.py               # Plots, save/load
│
├── data/                      # Saved datasets
├── models/                    # Trained models
├── assets/                    # Images / icons
└── notebooks/                 # Analysis notebooks
```

---

##  Technologies Used

* **Python 3.10+**
* **Streamlit** (dashboard UI)
* **yFinance** (data extraction)
* **Pandas / NumPy**
* **Scikit-Learn**
* **TensorFlow / Keras**
* **Matplotlib**
* **Joblib**

---

##  Installation

### 1. Clone the Repository

```
git clone https://github.com/yourusername/price-prediction-dashboard.git
cd price-prediction-dashboard
```

### 2. Install Dependencies

```
pip install -r requirements.txt
```

---

## ▶ Run the Dashboard

```
streamlit run dashboard.py
```

This will open the dashboard in your browser.

---

##  How It Works

1. User selects **Ticker**, **Model**, and **Date Range**
2. Data loads using **yFinance**
3. Preprocessing module scales & sequences data
4. Selected ML/DL model trains
5. Predictions generated & plotted
6. Dashboard displays accuracy + charts

---

##  Models Included

### ✔ Linear Regression

Simple baseline regression.

### ✔ Random Forest Regressor

Tree-based ensemble model.

### ✔ ANN

Fully connected neural network.

### ✔ RNN & LSTM

Best for time-series forecasting.

---

##  Screenshots

(Add your dashboard screenshots here)

---

##  Contributing

Feel free to open issues or pull requests.

---

##  License

This project is licensed under the MIT License.

---

##  Show Your Support

If you like the project, thank you in advance
