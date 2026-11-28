import matplotlib.pyplot as plt
import numpy as np
from stocknews import StockNews
import pandas as pd
import streamlit as st
import yfinance as yf
import datetime
from alpha_vantage.fundamentaldata import FundamentalData
import requests as rq
import tweepy
import config
import main
import matplotlib.dates as mdates


def relativeret(df):
    rel = df.pct_change()
    cumret = (1+rel).cumprod() - 1
    cumret = cumret.fillna(0)
    return cumret


def dashboard():

    st.sidebar.title("Options")
    options = st.sidebar.selectbox("DashBoards",{"Real-Time Data","Predictions", "News", "Stock Recommendations"})
    st.title(options)

    if options == 'Predictions':
        st.subheader("Prediction making using ML")

        start = st.date_input('Start Date', pd.to_datetime('2020-01-01'))
        end = st.date_input('End Date', datetime.date.today())  # pd.to_datetime('today')

        stock = st.text_input('Enter Stock for Prediction:', value='AAPL', max_chars=(10))

        button_clicked = st.button("Start Training")

        if button_clicked:
            progress_bar = st.progress(0)

            with st.spinner("Training models... Please wait."):
                prediction_data = main.train(stock, progress_bar, start, end)

            st.success("Training completed!")

            # Display the charts
            st.subheader("Prediction Charts")

            chart_data_stock = prediction_data['chart_data_stock']
            st.text("Stock Price Development")
            st.line_chart(chart_data_stock)

            chart_data_rsi = prediction_data['chart_data_rsi']
            st.text("Stock RSI Development")
            st.line_chart(chart_data_rsi)

            chart_data_volume = prediction_data['chart_data_volume']
            st.text("Stock Volume Development")
            st.line_chart(chart_data_volume)

            chart_data_macd = prediction_data['chart_data_macd']
            st.text("Stock MACD Development")
            st.line_chart(chart_data_macd)

    if options == 'Real-Time Data':
        st.subheader("Real-Time Data and Price Comparison")


        symbol = st.sidebar.text_input("Symbol", value='AAPL', max_chars=10)
        data = yf.download(symbol, start="2021-01-01", end=datetime.date.today())

        st.subheader("Stock Price Chart")

        # Calculate price change
        price_change = data["Close"].iloc[-1] - data["Close"].iloc[0]
        percent_change = (price_change / data["Close"].iloc[0]) * 100

        # Display price change
        st.write("Price Change: ", round(price_change, 2))
        st.write("Percent Change: ", round(percent_change, 2), "%")

        st.line_chart(data["Close"])

        pricing_data, fundamental_data = st.tabs(["Pricing Data", "Fundamental Data"])

        st.subheader(f"Stock Symbol: {symbol}")

        with pricing_data:
            st.header("Price Movements")
            data2 = data
            data2['% Change'] = data['Adj Close'] / data['Adj Close'].shift(1)
            data2.dropna(inplace=True)
            st.write(data2)
            annual_return = data2['% Change'].mean()*252*100
            st.write('Annual Return: ', annual_return, '%')
            stdev = np.std(data2['% Change'])*np.sqrt(252)
            st.write('Standard Deviation: ', stdev, '%')

        with fundamental_data:
            st.header("Fundamentals")

            key = 'NWRTYM61J2HUSYUC'
            fd = FundamentalData(key,output_format='pandas')

            st.subheader("Balance Sheet")
            balance_sheet = fd.get_balance_sheet_annual(symbol)[0]
            bs = balance_sheet.T[2:]
            bs.columns = list(balance_sheet.T.iloc[0])
            st.write(bs)

            st.subheader('Income Statement')
            income_statement = fd.get_income_statement_annual(symbol)[0]
            is1 = income_statement.T[2:]
            is1.columns = list(income_statement.T.iloc[0])
            st.write(is1)

            st.subheader("Cash Flow Statement")
            cash_flow = fd.get_cash_flow_annual(symbol)[0]
            cf = cash_flow.T[2:]
            cf.columns = list(cash_flow.T.iloc[0])
            st.write(cf)

        st.header("Historical Data and Price Comparison")

        dropdown = st.text_input('Select your Assets', symbol)

        start = st.date_input('Start Date', pd.to_datetime('2020-01-01'))
        end = st.date_input('End Date', datetime.date.today()) #pd.to_datetime('today')

        if len(dropdown) > 0:
            df = relativeret(yf.download(dropdown,start,end)['Adj Close'])
            #Returns
            st.line_chart(df)

    if options == 'News':
        st.subheader("Latest News from the Stock Market")

        symbol = st.sidebar.text_input("Symbol", value='AAPL', max_chars=10)

        st.header(f'News of {symbol}')
        sn = StockNews(symbol, save_news=False)
        df_news = sn.read_rss()
        for i in range(10):
            st.subheader(f'News {i+1}')
            st.write(df_news['published'][i])
            st.write(df_news['title'][i])
            st.write(df_news['summary'][i])
            title_sentiment = df_news['sentiment_title'][i]
            st.write(f'Title Sentiment {title_sentiment}')
            news_sentiment = df_news['sentiment_summary'][i]
            st.write(f'News Sentiment {news_sentiment}')


        st.subheader("Tweets")

       # auth = tweepy.OAuthHandler(config.TWITTER_CONSUMER_KEY, config.TWITTER_CONSUMER_SECRET)
       # auth.set_access_token(config.TWITTER_ACCESS_TOKEN, config.TWITTER_ACCESS_TOKEN_SECRET)
       # api = tweepy.API(auth)

       # for username in config.TWITTER_USERNAMES:
       #     user_tweets = tweepy.Cursor(api.user_timeline, screen_name=username).items()

       #     st.subheader(username)

       #     for tweet in user_tweets:
       #         if '$' in tweet.text:
       #             words = tweet.text.split(' ')
       #             for word in words:
       #                 if word.startswith('$') and word[1:].isalpha():
       #                     symbol = word[1:]
       #                     st.write(symbol)
       #                     st.write(tweet.text)
       #                     st.image(f"https://finviz.com/chart.ashx?t={symbol}")

    if options == 'Stock Recommendations':
        st.subheader('Recommended Stock Trading Activity Based on Algorithmic Strategies')





    #if options == 'About Me':
    #    st.subheader("About me page")
    #st.write("Regular Text")


dashboard()

