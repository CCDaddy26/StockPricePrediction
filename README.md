# LSTM Stock Price Prediction

## Overview
This project uses **LSTM (Long Short-Term Memory)** deep learning to predict stock prices.  
It fetches historical stock data from **Yahoo Finance**, trains an LSTM model, and predicts future closing prices.

## Features
- Fetches real-time stock data with `yfinance`
- Preprocesses data with `scikit-learn`
- Uses LSTM model from `TensorFlow/Keras`
- Visualizes predictions vs actual prices with `Matplotlib`

## How to Run
1. Install Python 3.10+  
2. Install required libraries:
```bash
pip install -r requirements.txt

python stock_predictor.py
