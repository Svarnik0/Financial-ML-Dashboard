import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import LSTM, Dense
import matplotlib.pyplot as plt


def predict_volume(stock, start, end):
    # Download and preprocess data
    data = yf.download(tickers=stock, start=start, end=end)
    data.dropna(inplace=True)
    data_set = data[['Volume']].copy()
    sc = MinMaxScaler(feature_range=(0, 1))
    data_set_scaled = sc.fit_transform(data_set)

    # Prepare data for LSTM model
    backcandles = 30
    X = []
    y = []
    for i in range(backcandles, data_set_scaled.shape[0]):
        X.append(data_set_scaled[i - backcandles:i, :])
        y.append(data_set_scaled[i, 0])  # Use Volume as the target variable
    X, y = np.array(X), np.array(y)

    # Split data into train and test sets
    splitlimit = int(len(X) * 0.8)
    X_train, X_test = X[:splitlimit], X[splitlimit:]
    y_train, y_test = y[:splitlimit], y[splitlimit:]

    # Build and train the LSTM model
    model = Sequential()
    model.add(LSTM(units=50, return_sequences=True, input_shape=(backcandles, 1)))
    model.add(LSTM(units=50))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    model.fit(X_train, y_train, epochs=30, batch_size=15, validation_split=0.1)

    # Make predictions
    y_pred = model.predict(X_test)

    # Plot actual and predicted volume values
    chart_data_volume = pd.DataFrame({"Test": y_test.flatten(), "Pred": y_pred.flatten()})

    return chart_data_volume


