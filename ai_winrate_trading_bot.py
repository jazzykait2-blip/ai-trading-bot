import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt

# Download SPY data
print("Downloading SPY data...")
df = yf.download('SPY', start='2021-01-01', end='2023-12-31')
df['Return'] = df['Close'].pct_change()
df['Signal'] = np.where(df['Return'].shift(-1) > 0, 1, 0)  # 1 if next day is positive

# Feature engineering
df['MA5'] = df['Close'].rolling(5).mean()
df['MA10'] = df['Close'].rolling(10).mean()
df['MA20'] = df['Close'].rolling(20).mean()
df['Vol5'] = df['Volume'].rolling(5).mean()
df = df.dropna()

# ML data
features = ['MA5', 'MA10', 'MA20', 'Vol5', 'Return']
X = df[features].values
y = df['Signal'].values

# Split into train/test, no shuffle to prevent lookahead bias
split = int(len(df) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]
dates_test = df.index[split:]

# Train model
print("Training RandomForest model...")
clf = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

# Win rate calculation
correct = (y_pred == y_test)
win_rate = np.mean(correct)
print(f'\n========== BACKTEST RESULTS ==========')
print(f'Win Rate: {win_rate*100:.2f}%')

# Backtest results
positions = np.where(y_pred == 1, 1, 0)  # Only long, can extend to short
test_returns = df['Return'].iloc[split:].values
strategy_returns = positions * test_returns

equity_curve = (1 + strategy_returns).cumprod()

total_return = equity_curve[-1] - 1
years = (dates_test[-1] - dates_test[0]).days / 365.25
cagr = equity_curve[-1]**(1/years) - 1

print(f'Total Return: {total_return*100:.2f}%')
print(f'CAGR: {cagr*100:.2f}%')
print(f'=====================================')
print(f'Max Drawdown: {(equity_curve / equity_curve.cummax() - 1).min()*100:.2f}%')
print(f'Number of Trades: {np.sum(np.diff(positions) != 0)}')
print(f'\n')

# Plot
plt.figure(figsize=(12,6))
plt.plot(dates_test, equity_curve, label='AI Strategy', linewidth=2, color='blue')
plt.plot(dates_test, (1 + test_returns).cumprod(), label='Buy & Hold (SPY)', linewidth=2, color='green')
plt.legend(fontsize=12)
plt.title('AI Trading Bot Backtest: Strategy vs Buy & Hold', fontsize=14, fontweight='bold')
plt.xlabel('Date', fontsize=12)
plt.ylabel('Cumulative Return', fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('backtest_results.png', dpi=150)
print('Chart saved as backtest_results.png')
plt.show()