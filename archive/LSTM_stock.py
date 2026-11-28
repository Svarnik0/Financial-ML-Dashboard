from keras import optimizers
import streamlit as st
from sklearn.preprocessing import MinMaxScaler
from keras.callbacks import History
from keras.models import Model
from keras.layers import Dense, Dropout, LSTM, Input, Activation, concatenate
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf
import pandas_ta as ta


def predict_target_variable(stock, start, end):

    data = yf.download(tickers=stock, start=start, end=end)
    data.head(10)
    # Adding indicators
    data['RSI'] = ta.rsi(data.Close, length=15)
    data['EMAF'] = ta.ema(data.Close, length=20)
    data['EMAM'] = ta.ema(data.Close, length=100)
    data['EMAS'] = ta.ema(data.Close, length=150)

    data['Target'] = data['Adj Close'] - data.Open
    data['Target'] = data['Target'].shift(-1)

    data['TargetClass'] = [1 if data.Target[i] > 0 else 0 for i in range(len(data))]

    data['TargetNextClose'] = data['Adj Close'].shift(-1)

    data.dropna(inplace=True)
    data.reset_index(inplace=True)
    data.drop(['Volume', 'Close', 'Date'], axis=1, inplace=True)

    data_set = data.iloc[:, 0:11]  # .values
    pd.set_option('display.max_columns', None)

    data_set.head(20)

    sc = MinMaxScaler(feature_range=(0, 1))
    data_set_scaled = sc.fit_transform(data_set)
    print(data_set_scaled)


    X = []

    backcandles = 30
    print(data_set_scaled.shape[0])
    for j in range(8):
        X.append([])
        for i in range(backcandles, data_set_scaled.shape[0]):  # backcandles+2
            X[j].append(data_set_scaled[i - backcandles:i, j])


    X = np.moveaxis(X, [0], [2])


    X, yi = np.array(X), np.array(data_set_scaled[backcandles:, -1])
    y = np.reshape(yi, (len(yi), 1))


    print(X)
    print(X.shape)
    print(y)
    print(y.shape)

    splitlimit = int(len(X) * 0.8)
    print(splitlimit)
    X_train, X_test = X[:splitlimit], X[splitlimit:]
    y_train, y_test = y[:splitlimit], y[splitlimit:]
    print(X_train.shape)
    print(X_test.shape)
    print(y_train.shape)
    print(y_test.shape)
    print(y_train)

    np.random.seed(10)

    lstm_input = Input(shape=(backcandles, 8), name='lstm_input')
    inputs = LSTM(150, name='first_layer')(lstm_input)
    inputs = Dense(1, name='dense_layer')(inputs)
    output = Activation('linear', name='output')(inputs)
    model = Model(inputs=lstm_input, outputs=output)
    adam = optimizers.Adam()
    model.compile(optimizer=adam, loss='mse')
    model.fit(x=X_train, y=y_train, batch_size=15, epochs=30, shuffle=True, validation_split=0.1)

    y_pred = model.predict(X_test)

    for i in range(10):
        print(y_pred[i], y_test[i])

    chart_data_stock = pd.DataFrame({"Test": y_test.flatten(), "Pred": y_pred.flatten()})

    return chart_data_stock





