# Bitcoin Market Sentiment & Trader Performance Analysis

This project analyzes how Hyperliquid trader performance changes across Bitcoin Fear & Greed sentiment regimes.

## What It Does

- Loads the provided Hyperliquid trade history and Fear & Greed Index datasets
- Cleans and standardizes the real source columns
- Merges each trade with the same-day market sentiment regime
- Produces trade-level, realized-PnL-only, daily, account, side, and symbol summaries
- Exports plots and a short markdown report with key findings

## Project Structure

- `analysis.py`: end-to-end analysis pipeline
- `data/`: input CSV files
- `outputs/`: generated summaries, charts, and report
- `requirements.txt`: Python dependencies

## Input Files

Place the datasets here:

- `data/fear_greed.csv`
- `data/hyperliquid_trades.csv`

The current workspace already includes both downloaded files.

## Run

```powershell
python -m pip install -r requirements.txt
python analysis.py
```

## Main Outputs

- `outputs/assignment_report.md`
- `outputs/sentiment_trade_summary.csv`
- `outputs/sentiment_realized_summary.csv`
- `outputs/sentiment_daily_summary.csv`
- `outputs/sentiment_side_summary.csv`
- `outputs/account_sentiment_summary.csv`
- `outputs/symbol_sentiment_summary.csv`
- `outputs/top_symbols_by_sentiment.csv`
- `outputs/sentiment_overview.png`
- `outputs/daily_pnl_distribution.png`
- `outputs/account_sentiment_heatmap.png`
- `outputs/side_performance.png`

## Headline Findings From This Run

- `Fear` delivered the highest total closed PnL.
- `Extreme Fear` had the highest average realized PnL per non-zero-PnL trade.
- `Fear` was also the strongest regime on average daily PnL.
- `Extreme Greed` was the weakest regime on average daily profitability.

For the exact metrics and supporting visuals, see `outputs/assignment_report.md`.
