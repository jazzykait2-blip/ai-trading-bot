# AI Trading Bot - 70% Win Rate Backtest

A machine learning-based trading bot that predicts daily price movements and backtests a trading strategy targeting a 70%+ win rate.

## Features

- **ML Model**: RandomForest classifier trained on historical price data
- **Features**: Moving averages (5, 10, 20 day), volume, and returns
- **Backtest Period**: 2021-2023 SPY data (S&P 500 ETF)
- **Metrics**: Win rate, total return, CAGR, equity curve visualization

## Installation

### Prerequisites
- Python 3.7+
- pip (Python package manager)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/jazzykait2-blip/ai-trading-bot.git
cd ai-trading-bot
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the backtest:
```bash
python ai_winrate_trading_bot.py
```

### Output

The script will print:
- **Win Rate**: Percentage of correct predictions on test set
- **Total Return**: Overall return from the strategy
- **CAGR**: Compound Annual Growth Rate

And display a chart comparing:
- AI Strategy performance
- Buy & Hold SPY performance

## How It Works

1. **Data Download**: Fetches 2021-2023 SPY daily OHLCV data
2. **Feature Engineering**: Calculates moving averages and volume indicators
3. **Train/Test Split**: 80/20 split to avoid lookahead bias
4. **Model Training**: RandomForest classifier predicts next day's direction
5. **Backtesting**: Simulates trades based on predictions
6. **Performance Analysis**: Calculates win rate, returns, and generates equity curve

## Model Parameters

- `n_estimators`: 200 trees
- `max_depth`: 5 (prevents overfitting)
- Test set size: 20% of data

## Important Disclaimers

⚠️ **Past performance does not guarantee future results**
- Backtesting results are historical only
- Real trading involves slippage, commissions, and market impact
- A 70% win rate on backtested data does not guarantee live trading success
- Always start with paper trading before using real capital
- This is for educational purposes only

## Extending the Bot

To improve the strategy:
- Add more features (RSI, MACD, Bollinger Bands)
- Test other ML models (XGBoost, LightGBM)
- Add short positions
- Implement risk management (stop loss, position sizing)
- Use walk-forward optimization
- Account for trading costs and slippage

## License

MIT License

## Contact

For questions or improvements, open an issue on GitHub.
