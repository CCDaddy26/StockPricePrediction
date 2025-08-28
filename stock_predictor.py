# Simple Stock Price Predictor
import yfinance as yf
import matplotlib.pyplot as plt

# Download stock data
ticker = "AAPL"  # Apple stock
data = yf.download(ticker, start="2020-01-01", end="2023-01-01")

# Show first 5 rows
print(data.head())

# Plot closing price
plt.plot(data['Close'])
plt.title(f"{ticker} Closing Price")
plt.xlabel("Date")
plt.ylabel("Price")
plt.show()
