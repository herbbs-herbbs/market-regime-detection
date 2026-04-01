
import yfinance as yf
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

import os
os.makedirs("results", exist_ok=True)

# Download data (S&P 500 ETF as proxy)
data = yf.download("SPY", start="2015-01-01", end="2024-01-01")

# Keep relevant columns
data.columns = data.columns.droplevel(1)

data = data[['Close']]

# Calculate returns
data['Returns'] = data['Close'].pct_change()

data.dropna(inplace=True) #Removes NA values

print(data.head())

data['Volatility'] = data['Returns'].rolling(window=20).std()

# Moving averages
data['MA_50'] = data['Close'].rolling(window=50).mean() #MOVING AVERAGES
data['MA_200'] = data['Close'].rolling(window=200).mean() #Comparing short term and long term behaviour

# Momentum
data['Momentum'] = (data['Close'] - data['MA_50']) / data['MA_50'] #How price deviates from its average, returns over last N days, normalised such that it is scale independent

data.dropna(inplace=True)

features = data[['Returns', 'Volatility', 'Momentum']]

kmeans = KMeans(n_clusters=3, random_state=42) #Sorts days into clusters, labelled market behaviour
data['Regime'] = kmeans.fit_predict(features)

print(data.groupby('Regime')[['Returns','Volatility','Momentum']].mean())

plt.plot(data.index, data['Close'], color='black', alpha=0.3)

for regime in data['Regime'].unique():
    subset = data[data['Regime'] == regime]
    plt.scatter(subset.index, subset['Close'], label=f'Regime {regime}', s=5)

plt.legend()
plt.title("Market Regimes Over Time")
plt.xlabel("Date")
plt.ylabel("Price")
plt.savefig("results/market_regimes_over_time.png")
plt.show()

data['Strategy_Returns'] = 0 #Creates new column

data['Strategy_Returns'] = 0.0  # important: float, not int

# Trend-following
data.loc[data['Regime'] == 0, 'Strategy_Returns'] = data['Returns']

# Mean reversion
data.loc[data['Regime'] == 1, 'Strategy_Returns'] = -data['Returns']
        
data['Cumulative_Market'] = (1 + data['Returns']).cumprod() #If i did nothing, just looking at the cumulative behaviour of the market
data['Cumulative_Strategy'] = (1 + data['Strategy_Returns']).cumprod() #Looks at if i followed my model

plt.figure(figsize=(12,6))
plt.plot(data['Cumulative_Market'], label='Market') 
plt.plot(data['Cumulative_Strategy'], label='Strategy')
plt.legend()
plt.title("Strategy vs Market Performance")
plt.xlabel("Date")
plt.ylabel("Cumulative Returns")
plt.savefig("results/strategy_vs_market_performance.png")
plt.show()
