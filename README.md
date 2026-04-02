# Market Regime Detection & Trading Strategy

## 🚀 Overview
This project builds a machine learning system to identify different market regimes using financial time-series data and evaluates a regime-based trading strategy.

Using historical S&P 500 data, I applied K-Means clustering to classify market conditions based on volatility, returns, and momentum. I then designed a simple adaptive trading strategy and evaluated its performance through backtesting.

---

## 🎯 Objectives
- Identify distinct market regimes using unsupervised learning  
- Engineer meaningful financial features  
- Apply regime-dependent trading strategies  
- Evaluate performance against a buy-and-hold benchmark  

---

## 📊 Methodology

### 1. Data Collection
- Source: Yahoo Finance (SPY ETF)
- Period: 2015–2024

### 2. Feature Engineering
- Returns (percentage change)
- Volatility (20-day rolling standard deviation)
- Moving averages (50-day, 200-day)
- Momentum (normalised deviation from 50-day moving average)

### 3. Clustering
- Algorithm: K-Means (k=3)
- Input features: Returns, Volatility, Momentum

### 4. Strategy Design
- Regime-based strategy:
  - Trending markets → trend-following
  - Volatile markets → mean reversion
  - Neutral markets → no position

### 5. Backtesting
- Compared cumulative returns of:
  - Strategy
  - Buy-and-hold benchmark

---

## 📈 Results

### Market Regimes
![Market Regimes](results/market_regimes_over_time.png)

### Strategy vs Market Performance
![Strategy Performance](results/strategy_vs_market_performance.png)

---

## 🧠 Regime Interpretation

| Regime | Characteristics | Interpretation |
|--------|----------------|---------------|
| 0 | High volatility, negative returns, negative momentum | Turbulent / bearish market |
| 1 | Low volatility, positive returns, positive momentum | Stable upward trend |
| 2 | Moderate volatility, near-zero returns | Sideways / neutral market |

---

## 📊 Performance Evaluation

- Strategy performance evaluated using cumulative returns
- Compared against passive market benchmark

*(Optional: Add Sharpe ratio here if you include it)*

---

## ⚠️ Limitations

- K-Means assumes static clusters and does not capture time dynamics  
- No transaction costs or slippage included  
- Strategy rules are heuristic rather than learned  
- Model does not account for macroeconomic factors  

---

## 🛠️ Technologies Used

- Python  
- Pandas  
- NumPy  
- scikit-learn  
- Matplotlib  
- yfinance  

---

## 🚀 How to Run

```bash
pip install -r requirements.txt
python regime_detection_model.py
