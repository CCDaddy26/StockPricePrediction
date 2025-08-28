# LSTM Stock Price Prediction - Daniel
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# 1️⃣ Download stock data
ticker = "AAPL"  # You can change to TSLA, MSFT, etc.
df = yf.download(ticker, start="2015-01-01", end="2025-01-01")
data = df[['Close']].values

# 2️⃣ Scale data between 0 and 1
scaler = MinMaxScaler(feature_range=(0,1))
scaled_data = scaler.fit_transform(data)

# 3️⃣ Create sequences for LSTM
def create_sequences(dataset, time_step=60):
    X, Y = [], []
    for i in range(time_step, len(dataset)):
        X.append(dataset[i-time_step:i, 0])
        Y.append(dataset[i, 0])
    return np.array(X), np.array(Y)

train_size = int(len(scaled_data) * 0.8)
train_data = scaled_data[:train_size]
test_data = scaled_data[train_size:]

X_train, Y_train = create_sequences(train_data)
X_test, Y_test = create_sequences(test_data)

# Reshape for LSTM [samples, time_steps, features]
X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))
X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

# 4️⃣ Build LSTM model
model = Sequential()
model.add(LSTM(50, return_sequences=True, input_shape=(X_train.shape[1],1)))
model.add(Dropout(0.2))
model.add(LSTM(50, return_sequences=False))
model.add(Dropout(0.2))
model.add(Dense(25))
model.add(Dense(1))

model.compile(optimizer='adam', loss='mean_squared_error')

# 5️⃣ Train the model
model.fit(X_train, Y_train, batch_size=32, epochs=5)

# 6️⃣ Make predictions
predictions = model.predict(X_test)
predictions = scaler.inverse_transform(predictions)

# 7️⃣ Plot results
plt.figure(figsize=(14,6))
plt.plot(df.index[train_size+60:], scaler.inverse_transform(test_data[60:]), color='blue', label='Actual Price')
plt.plot(df.index[train_size+60:], predictions, color='red', label='Predicted Price')
plt.title(f'{ticker} Stock Price Prediction')
plt.xlabel('Date')
plt.ylabel('Price')
plt.legend()
plt.show()
