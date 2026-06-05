# Bitcoin Market Sentiment vs Trader Performance

## Scope
- Trade sample: 2024-03-13 to 2025-05-01
- Total trades analyzed: 26,316
- Distinct trader accounts: 7

## Executive Summary
- `Fear` delivered the highest total closed PnL at $1,557,933.
- `Extreme Fear` produced the highest average realized PnL per non-zero-PnL trade at $603.
- On a daily basis, `Fear` was the strongest regime with average daily PnL of $26,406.
- `Extreme Greed` was the weakest regime on daily profitability with average daily PnL of $2,696.
- The most profitable account overall was `0x083384f897ee0f19899168e3b1bec365f52a9012` with aggregate closed PnL of $1,600,230.

## Key Findings
- Fear regimes combined high scale and profitability: `Fear` generated $1,557,933 across 8,996 trades.
- Extreme conditions were asymmetric: `Extreme Fear` had the highest realized trade payoff, while `Extreme Greed` had the lowest average daily PnL.
- Trader behavior shifted by side: the best sentiment/side combinations were `Extreme Fear` BUY ($505 avg PnL), `Fear` BUY ($271 avg PnL), `Neutral` SELL ($174 avg PnL).
- Profit concentration was meaningful: the top account outperformed peers materially, which suggests strategy edge varies more by trader than by market regime alone.

## Strategy Implications
- Increase risk budget selectively during `Fear` and `Extreme Fear` days, where realized trade payoffs were strongest in this sample.
- Be more selective in `Extreme Greed`, where daily profitability was weakest despite a relatively high share of positive days.
- Bias toward `SELL` trades in `Neutral`, `Greed`, and `Extreme Greed` regimes, while `BUY` trades were most effective in `Fear` and `Extreme Fear`.
- Monitor account-level specialization. Some traders were consistently strong only in a subset of sentiment regimes, which supports regime-aware capital allocation.

## Top Symbols by Sentiment
- Extreme Fear: `HYPE` ($160,623), `ETH` ($132,999), `SOL` ($15,700), `GMX` ($622), `AVAX` ($143)
- Fear: `ETH` ($681,946), `SOL` ($376,803), `BTC` ($331,635), `HYPE` ($118,971), `LAYER` ($13,189)
- Neutral: `@107` ($203,519), `ETH` ($158,475), `BTC` ($85,020), `SOL` ($80,940), `ZRO` ($36,166)
- Greed: `SOL` ($459,866), `BTC` ($157,960), `ZRO` ($145,563), `BERA` ($82,117), `JUP` ($38,295)
- Extreme Greed: `@107` ($137,079), `BTC` ($83,903), `SOL` ($35,263), `AAVE` ($8,705), `GRASS` ($111)

## Deliverables
- `outputs/sentiment_trade_summary.csv`
- `outputs/sentiment_realized_summary.csv`
- `outputs/sentiment_daily_summary.csv`
- `outputs/sentiment_side_summary.csv`
- `outputs/account_sentiment_summary.csv`
- `outputs/top_symbols_by_sentiment.csv`
- `outputs/sentiment_overview.png`
- `outputs/daily_pnl_distribution.png`
- `outputs/account_sentiment_heatmap.png`
- `outputs/side_performance.png`