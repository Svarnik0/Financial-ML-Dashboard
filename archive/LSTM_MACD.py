import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
import pandas_ta as ta
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import LSTM, Dense


def calculate_macd(data):
    ema_12 = data['Close'].ewm(span=12, adjust=False).mean()
    ema_26 = data['Close'].ewm(span=26, adjust=False).mean()
    macd_line = ema_12 - ema_26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def predict_macd(stock, start, end):
    # Download and preprocess data
    data = yf.download(tickers=stock, start=start, end=end, auto_adjust=True)
    data['MACD'], data['Signal'], data['Histogram'] = calculate_macd(data)

    # Drop rows with missing values
    data.dropna(inplace=True)

    # Prepare data for LSTM model
    backcandles = 30

    # Prepare X and y data
    X = []
    y = []

    for i in range(backcandles, data.shape[0]):
        X.append(data.iloc[i - backcandles:i, :]['MACD'].values)
        y.append(data.iloc[i]['MACD'])

    X = np.array(X)
    y = np.array(y)

    # Split data into train and test sets
    split_limit = int(len(X) * 0.8)
    X_train, X_test = X[:split_limit], X[split_limit:]
    y_train, y_test = y[:split_limit], y[split_limit:]

    # Reshape y_train and y_test
    y_train = y_train.reshape(-1, 1)
    y_test = y_test.reshape(-1, 1)

    # Scale the data
    X_scaler = MinMaxScaler(feature_range=(0, 1))
    y_scaler = MinMaxScaler(feature_range=(0, 1))
    X_train_scaled = X_scaler.fit_transform(X_train)
    X_test_scaled = X_scaler.transform(X_test)
    y_train_scaled = y_scaler.fit_transform(y_train)
    y_test_scaled = y_scaler.transform(y_test)

    # Reshape data for LSTM input
    X_train_reshaped = np.reshape(X_train_scaled, (X_train_scaled.shape[0], X_train_scaled.shape[1], 1))
    X_test_reshaped = np.reshape(X_test_scaled, (X_test_scaled.shape[0], X_test_scaled.shape[1], 1))

    # Build and train the LSTM model
    model = Sequential()
    model.add(LSTM(units=50, return_sequences=True, input_shape=(backcandles, 1)))
    model.add(LSTM(units=50))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    model.fit(X_train_reshaped, y_train_scaled, epochs=30, batch_size=15, validation_split=0.1)

    # Make predictions
    y_pred_scaled = model.predict(X_test_reshaped)

    # Rescale predictions to original range
    y_pred = y_scaler.inverse_transform(y_pred_scaled)
    y_test = y_scaler.inverse_transform(y_test_scaled)

    # Plot actual MACD and predicted MACD
    chart_data_macd = pd.DataFrame({"Test": y_test.flatten(), "Pred": y_pred.flatten()})

    return chart_data_macd
