import threading
import LSTM_RSI as lstm2
import LSTM_stock as lstm1
import LSTM_volume as lstm3
import LSTM_MACD as lstm4
import subprocess
import dashboard as db


def boot():
    command = "streamlit run C:/Users/Nick/PycharmProjects/pythonProject6/dashboard.py"
    # Execute the command in the console
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    # Check the command output
    if result.returncode == 0:
        # Command executed successfully
        print("Command output:")
        print(result.stdout)
    else:
        # Command execution failed
        print("Command failed with error:")
        print(result.stderr)


def train(stock, progress_bar, start , end):
    total_steps = 4  # Total number of steps in the training process

    # Create a progress variable to keep track of progress
    progress = 0

    prediction_data = {}

    def predict_stock(progress):
        prediction_data['chart_data_stock'] = lstm1.predict_target_variable(stock, start, end)

    def predict_rsi(progress):
        prediction_data['chart_data_rsi'] = lstm2.predict_rsi(stock, start, end)

    def predict_volume(progress):
        prediction_data['chart_data_volume'] = lstm3.predict_volume(stock, start, end)

    def predict_macd(progress):
        prediction_data['chart_data_macd'] = lstm4.predict_macd(stock, start, end)
        progress += 1
        progress_bar.progress(progress / total_steps)

    lstm_main_thread = threading.Thread(target=predict_stock, args=(progress,))
    lstm_rsi_thread = threading.Thread(target=predict_rsi, args=(progress,))
    lstm_vol_thread = threading.Thread(target=predict_volume, args=(progress,))
#   lstm_macd_thread = threading.Thread(target=predict_macd, args=(progress,))

    lstm_main_thread.start()
    lstm_rsi_thread.start()
    lstm_vol_thread.start()
#   lstm_macd_thread.start()

    lstm_main_thread.join()
    progress += 1
    progress_bar.progress(progress / total_steps)

    lstm_rsi_thread.join()
    progress += 1
    progress_bar.progress(progress / total_steps)

    lstm_vol_thread.join()
    progress += 1
    progress_bar.progress(progress / total_steps)

#   lstm_macd_thread.join()

    predict_macd(progress)

    return prediction_data


#boot()
#db.dashboard()