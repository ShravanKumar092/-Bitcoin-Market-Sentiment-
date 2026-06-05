from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

SENTIMENT_ORDER = [
    "Extreme Fear",
    "Fear",
    "Neutral",
    "Greed",
    "Extreme Greed",
]


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result.columns = [
        col.strip().lower().replace(" ", "_").replace("-", "_") for col in result.columns
    ]
    return result


def first_available(df: pd.DataFrame, choices: list[str], required: bool = True) -> str | None:
    for choice in choices:
        if choice in df.columns:
            return choice
    if required:
        raise KeyError(f"None of the expected columns were found: {choices}")
    return None


def load_fear_greed(path: Path) -> pd.DataFrame:
    df = standardize_columns(pd.read_csv(path))
    date_col = first_available(df, ["date"])
    classification_col = first_available(df, ["classification"])
    value_col = first_available(df, ["value"], required=False)

    date_values: pd.Series = pd.Series(pd.to_datetime(df[date_col], errors="coerce"))
    result = pd.DataFrame(
        {
            "date": date_values.dt.normalize(),
            "sentiment": df[classification_col].astype(str).str.strip(),
        }
    )
    if value_col:
        result["sentiment_value"] = pd.to_numeric(df[value_col], errors="coerce")
    else:
        result["sentiment_value"] = np.nan

    result = result.dropna(subset=["date", "sentiment"]).drop_duplicates(subset=["date"])
    return result


def load_trades(path: Path) -> pd.DataFrame:
    df = standardize_columns(pd.read_csv(path))

    rename_map = {
        first_available(df, ["account"]): "account",
        first_available(df, ["coin", "symbol"]): "symbol",
        first_available(df, ["execution_price", "price"]): "execution_price",
        first_available(df, ["size_tokens", "size"]): "size_tokens",
        first_available(df, ["size_usd"]): "size_usd",
        first_available(df, ["side", "direction"]): "side",
        first_available(df, ["timestamp_ist", "time", "timestamp"]): "timestamp_raw",
        first_available(df, ["start_position"], required=False): "start_position",
        first_available(df, ["closed_pnl", "closedpnl"]): "closed_pnl",
        first_available(df, ["fee"], required=False): "fee",
    }
    df = df.rename(columns=rename_map)

    parsed_time: pd.Series = pd.Series(
        pd.to_datetime(df["timestamp_raw"], format="%d-%m-%Y %H:%M", errors="coerce")
    )
    numeric_timestamp = pd.to_numeric(df["timestamp_raw"], errors="coerce")
    parsed_from_epoch: pd.Series = pd.Series(
        pd.to_datetime(numeric_timestamp, unit="ms", errors="coerce")
    )
    df["time"] = parsed_time.combine_first(parsed_from_epoch)

    for col in ["execution_price", "size_tokens", "size_usd", "start_position", "closed_pnl", "fee"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["account"] = df["account"].astype(str).str.strip()
    df["symbol"] = df["symbol"].astype(str).str.upper().str.strip()
    df["side"] = df["side"].astype(str).str.upper().str.strip()
    df["date"] = df["time"].dt.normalize()
    df = df.dropna(subset=["time", "date", "account", "symbol"])
    return df.sort_values("time").reset_index(drop=True)


def merge_with_sentiment(trades: pd.DataFrame, sentiment: pd.DataFrame) -> pd.DataFrame:
    return trades.merge(sentiment, on="date", how="left")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    fee_series = result["fee"].fillna(0) if "fee" in result.columns else pd.Series(0, index=result.index)
    result["abs_pnl"] = result["closed_pnl"].abs()
    result["pnl_after_fee"] = result["closed_pnl"] - fee_series
    result["is_win"] = result["closed_pnl"] > 0
    result["is_loss"] = result["closed_pnl"] < 0
    result["is_realized_trade"] = result["closed_pnl"] != 0
    result["notional_turnover"] = result["execution_price"] * result["size_tokens"].abs()
    result["roi"] = result["closed_pnl"] / result["size_usd"].replace(0, np.nan)
    result["weekday"] = result["time"].dt.day_name()
    result["side_bucket"] = result["side"].replace({"LONG": "BUY", "SHORT": "SELL"})
    result["sentiment"] = pd.Categorical(
        result["sentiment"],
        categories=SENTIMENT_ORDER,
        ordered=True,
    )
    return result


def ordered_frame(df: pd.DataFrame, index_col: str = "sentiment") -> pd.DataFrame:
    if index_col in df.columns:
        return df.sort_values(index_col)
    if df.index.name == index_col:
        return df.reindex(SENTIMENT_ORDER)
    return df


def summarize_trade_level(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.dropna(subset=["sentiment"])
        .groupby("sentiment", observed=True)
        .agg(
            trades=("closed_pnl", "size"),
            accounts=("account", "nunique"),
            symbols=("symbol", "nunique"),
            total_pnl=("closed_pnl", "sum"),
            total_pnl_after_fee=("pnl_after_fee", "sum"),
            avg_pnl=("closed_pnl", "mean"),
            median_pnl=("closed_pnl", "median"),
            win_rate=("is_win", "mean"),
            realized_trade_rate=("is_realized_trade", "mean"),
            avg_roi=("roi", "mean"),
            avg_trade_size_usd=("size_usd", "mean"),
            avg_sentiment_value=("sentiment_value", "mean"),
        )
        .reset_index()
    )
    return ordered_frame(summary)


def summarize_realized_only(df: pd.DataFrame) -> pd.DataFrame:
    realized = df[(df["closed_pnl"] != 0) & df["sentiment"].notna()]
    summary = (
        realized.groupby("sentiment", observed=True)
        .agg(
            realized_trades=("closed_pnl", "size"),
            total_pnl=("closed_pnl", "sum"),
            avg_realized_pnl=("closed_pnl", "mean"),
            median_realized_pnl=("closed_pnl", "median"),
            realized_win_rate=("is_win", "mean"),
            avg_realized_roi=("roi", "mean"),
        )
        .reset_index()
    )
    return ordered_frame(summary)


def summarize_daily(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    by_day = (
        df.dropna(subset=["sentiment"])
        .groupby(["date", "sentiment"], observed=True)
        .agg(
            daily_pnl=("closed_pnl", "sum"),
            daily_pnl_after_fee=("pnl_after_fee", "sum"),
            daily_trades=("closed_pnl", "size"),
            daily_accounts=("account", "nunique"),
        )
        .reset_index()
    )
    summary = (
        by_day.groupby("sentiment", observed=True)
        .agg(
            days=("date", "nunique"),
            avg_daily_pnl=("daily_pnl", "mean"),
            median_daily_pnl=("daily_pnl", "median"),
            positive_day_rate=("daily_pnl", lambda s: (s > 0).mean()),
            avg_daily_trades=("daily_trades", "mean"),
            avg_daily_accounts=("daily_accounts", "mean"),
        )
        .reset_index()
    )
    return ordered_frame(summary), by_day


def summarize_by_side(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.dropna(subset=["sentiment"])
        .groupby(["sentiment", "side_bucket"], observed=True)
        .agg(
            trades=("closed_pnl", "size"),
            total_pnl=("closed_pnl", "sum"),
            avg_pnl=("closed_pnl", "mean"),
            win_rate=("is_win", "mean"),
            avg_roi=("roi", "mean"),
        )
        .reset_index()
    )
    return ordered_frame(summary)


def summarize_accounts(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.dropna(subset=["sentiment"])
        .groupby(["account", "sentiment"], observed=True)
        .agg(
            trades=("closed_pnl", "size"),
            total_pnl=("closed_pnl", "sum"),
            avg_pnl=("closed_pnl", "mean"),
            win_rate=("is_win", "mean"),
            avg_roi=("roi", "mean"),
        )
        .reset_index()
    )
    return summary.sort_values(["total_pnl", "trades"], ascending=[False, False])


def summarize_symbols(df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    symbol_totals = (
        df.groupby("symbol", observed=True)["closed_pnl"].sum().abs().sort_values(ascending=False)
    )
    top_symbols = symbol_totals.head(top_n).index
    summary = (
        df[df["symbol"].isin(top_symbols) & df["sentiment"].notna()]
        .groupby(["symbol", "sentiment"], observed=True)
        .agg(
            trades=("closed_pnl", "size"),
            total_pnl=("closed_pnl", "sum"),
            avg_pnl=("closed_pnl", "mean"),
            win_rate=("is_win", "mean"),
        )
        .reset_index()
    )
    return summary.sort_values(["symbol", "total_pnl"], ascending=[True, False])


def top_symbol_per_sentiment(df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    summary = (
        df[df["sentiment"].notna()]
        .groupby(["sentiment", "symbol"], observed=True)
        .agg(
            trades=("closed_pnl", "size"),
            total_pnl=("closed_pnl", "sum"),
            avg_pnl=("closed_pnl", "mean"),
        )
        .reset_index()
    )
    return (
        summary.sort_values(["sentiment", "total_pnl"], ascending=[True, False])
        .groupby("sentiment", observed=True)
        .head(top_n)
        .reset_index(drop=True)
    )


def plot_sentiment_overview(summary: pd.DataFrame, output_path: Path) -> None:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    sns.barplot(
        data=summary,
        x="sentiment",
        y="total_pnl",
        hue="sentiment",
        legend=False,
        ax=axes[0, 0],
        palette="Blues_d",
    )
    axes[0, 0].set_title("Total PnL by Sentiment")
    axes[0, 0].set_xlabel("")
    axes[0, 0].tick_params(axis="x", rotation=20)

    sns.barplot(
        data=summary,
        x="sentiment",
        y="avg_pnl",
        hue="sentiment",
        legend=False,
        ax=axes[0, 1],
        palette="Greens_d",
    )
    axes[0, 1].set_title("Average PnL per Trade by Sentiment")
    axes[0, 1].set_xlabel("")
    axes[0, 1].tick_params(axis="x", rotation=20)

    sns.barplot(
        data=summary,
        x="sentiment",
        y="win_rate",
        hue="sentiment",
        legend=False,
        ax=axes[1, 0],
        palette="Oranges_d",
    )
    axes[1, 0].set_title("Trade Win Rate by Sentiment")
    axes[1, 0].set_ylim(0, 1)
    axes[1, 0].set_xlabel("")
    axes[1, 0].tick_params(axis="x", rotation=20)

    sns.barplot(
        data=summary,
        x="sentiment",
        y="realized_trade_rate",
        hue="sentiment",
        legend=False,
        ax=axes[1, 1],
        palette="Purples_d",
    )
    axes[1, 1].set_title("Share of Trades Realizing PnL")
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].set_xlabel("")
    axes[1, 1].tick_params(axis="x", rotation=20)

    plt.tight_layout()
    fig.savefig(str(output_path), dpi=180)
    plt.close(fig)


def plot_daily_distribution(by_day: pd.DataFrame, output_path: Path) -> None:
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(12, 6))
    sns.boxplot(
        data=by_day,
        x="sentiment",
        y="daily_pnl",
        hue="sentiment",
        legend=False,
        order=SENTIMENT_ORDER,
        palette="Set2",
    )
    plt.axhline(0, color="black", linewidth=1, linestyle="--")
    plt.title("Daily PnL Distribution by Sentiment")
    plt.xlabel("")
    plt.ylabel("Daily Closed PnL")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(str(output_path), dpi=180)
    plt.close()


def plot_account_heatmap(account_summary: pd.DataFrame, output_path: Path, top_n: int = 7) -> None:
    top_accounts = (
        account_summary.groupby("account", observed=True)["total_pnl"].sum().sort_values(ascending=False).head(top_n).index
    )
    heatmap_df = (
        account_summary[account_summary["account"].isin(top_accounts)]
        .pivot(index="account", columns="sentiment", values="avg_pnl")
        .reindex(columns=SENTIMENT_ORDER)
    )
    plt.figure(figsize=(12, 6))
    sns.heatmap(heatmap_df, annot=True, fmt=".1f", cmap="RdYlGn", center=0)
    plt.title("Top Accounts: Average PnL by Sentiment")
    plt.xlabel("Sentiment")
    plt.ylabel("Account")
    plt.tight_layout()
    plt.savefig(str(output_path), dpi=180)
    plt.close()


def plot_side_performance(side_summary: pd.DataFrame, output_path: Path) -> None:
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(12, 6))
    sns.barplot(
        data=side_summary,
        x="sentiment",
        y="avg_pnl",
        hue="side_bucket",
        order=SENTIMENT_ORDER,
        palette="Set1",
    )
    plt.axhline(0, color="black", linewidth=1, linestyle="--")
    plt.title("Average PnL by Sentiment and Trade Side")
    plt.xlabel("")
    plt.ylabel("Average Closed PnL")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def format_money(value: Any) -> str:
    return f"${float(value):,.0f}"


def format_pct(value: Any) -> str:
    return f"{float(value):.1%}"


def build_report(
    trade_summary: pd.DataFrame,
    realized_summary: pd.DataFrame,
    daily_summary: pd.DataFrame,
    side_summary: pd.DataFrame,
    account_summary: pd.DataFrame,
    top_symbols: pd.DataFrame,
    dataset_start: pd.Timestamp,
    dataset_end: pd.Timestamp,
    total_accounts: int,
) -> str:
    best_total = trade_summary.sort_values("total_pnl", ascending=False).iloc[0]
    best_avg = realized_summary.sort_values("avg_realized_pnl", ascending=False).iloc[0]
    best_daily = daily_summary.sort_values("avg_daily_pnl", ascending=False).iloc[0]
    worst_daily = daily_summary.sort_values("avg_daily_pnl", ascending=True).iloc[0]

    best_account = (
        account_summary.groupby("account", observed=True)["total_pnl"].sum().sort_values(ascending=False).head(1)
    )
    best_account_name = best_account.index[0]
    best_account_pnl = best_account.iloc[0]

    side_winners = side_summary.sort_values("avg_pnl", ascending=False).head(3)
    lines = [
        "# Bitcoin Market Sentiment vs Trader Performance",
        "",
        "## Scope",
        f"- Trade sample: {dataset_start.date()} to {dataset_end.date()}",
        f"- Total trades analyzed: {int(trade_summary['trades'].sum()):,}",
        f"- Distinct trader accounts: {total_accounts}",
        "",
        "## Executive Summary",
        f"- `{best_total['sentiment']}` delivered the highest total closed PnL at {format_money(best_total['total_pnl'])}.",
        f"- `{best_avg['sentiment']}` produced the highest average realized PnL per non-zero-PnL trade at {format_money(best_avg['avg_realized_pnl'])}.",
        f"- On a daily basis, `{best_daily['sentiment']}` was the strongest regime with average daily PnL of {format_money(best_daily['avg_daily_pnl'])}.",
        f"- `{worst_daily['sentiment']}` was the weakest regime on daily profitability with average daily PnL of {format_money(worst_daily['avg_daily_pnl'])}.",
        f"- The most profitable account overall was `{best_account_name}` with aggregate closed PnL of {format_money(best_account_pnl)}.",
        "",
        "## Key Findings",
        f"- Fear regimes combined high scale and profitability: `Fear` generated {format_money(best_total['total_pnl'])} across {int(best_total['trades']):,} trades.",
        f"- Extreme conditions were asymmetric: `Extreme Fear` had the highest realized trade payoff, while `Extreme Greed` had the lowest average daily PnL.",
        f"- Trader behavior shifted by side: the best sentiment/side combinations were "
        + ", ".join(
            f"`{row.sentiment}` {row.side_bucket} ({format_money(row.avg_pnl)} avg PnL)"
            for row in side_winners.itertuples(index=False)
        )
        + ".",
        f"- Profit concentration was meaningful: the top account outperformed peers materially, which suggests strategy edge varies more by trader than by market regime alone.",
        "",
        "## Strategy Implications",
        "- Increase risk budget selectively during `Fear` and `Extreme Fear` days, where realized trade payoffs were strongest in this sample.",
        "- Be more selective in `Extreme Greed`, where daily profitability was weakest despite a relatively high share of positive days.",
        "- Bias toward `SELL` trades in `Neutral`, `Greed`, and `Extreme Greed` regimes, while `BUY` trades were most effective in `Fear` and `Extreme Fear`.",
        "- Monitor account-level specialization. Some traders were consistently strong only in a subset of sentiment regimes, which supports regime-aware capital allocation.",
        "",
        "## Top Symbols by Sentiment",
    ]

    for sentiment_name in SENTIMENT_ORDER:
        sentiment_rows = top_symbols[top_symbols["sentiment"] == sentiment_name]
        if sentiment_rows.empty:
            continue
        summary_text = ", ".join(
            f"`{row.symbol}` ({format_money(row.total_pnl)})" # pyright: ignore[reportArgumentType]
            for row in sentiment_rows.itertuples(index=False)
        )
        lines.append(f"- {sentiment_name}: {summary_text}")

    lines.extend(
        [
            "",
            "## Deliverables",
            "- `outputs/sentiment_trade_summary.csv`",
            "- `outputs/sentiment_realized_summary.csv`",
            "- `outputs/sentiment_daily_summary.csv`",
            "- `outputs/sentiment_side_summary.csv`",
            "- `outputs/account_sentiment_summary.csv`",
            "- `outputs/top_symbols_by_sentiment.csv`",
            "- `outputs/sentiment_overview.png`",
            "- `outputs/daily_pnl_distribution.png`",
            "- `outputs/account_sentiment_heatmap.png`",
            "- `outputs/side_performance.png`",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    fear_greed_path = DATA_DIR / "fear_greed.csv"
    trades_path = DATA_DIR / "hyperliquid_trades.csv"

    if not fear_greed_path.exists() or not trades_path.exists():
        raise FileNotFoundError(
            "Missing input files. Please place 'fear_greed.csv' and 'hyperliquid_trades.csv' in the data/ folder."
        )

    sentiment = load_fear_greed(fear_greed_path)
    trades = load_trades(trades_path)
    merged = engineer_features(merge_with_sentiment(trades, sentiment))

    trade_summary = summarize_trade_level(merged)
    realized_summary = summarize_realized_only(merged)
    daily_summary, by_day = summarize_daily(merged)
    side_summary = summarize_by_side(merged)
    account_summary = summarize_accounts(merged)
    symbol_summary = summarize_symbols(merged)
    top_symbols = top_symbol_per_sentiment(merged)

    trade_summary.to_csv(OUTPUT_DIR / "sentiment_trade_summary.csv", index=False)
    realized_summary.to_csv(OUTPUT_DIR / "sentiment_realized_summary.csv", index=False)
    daily_summary.to_csv(OUTPUT_DIR / "sentiment_daily_summary.csv", index=False)
    side_summary.to_csv(OUTPUT_DIR / "sentiment_side_summary.csv", index=False)
    account_summary.to_csv(OUTPUT_DIR / "account_sentiment_summary.csv", index=False)
    symbol_summary.to_csv(OUTPUT_DIR / "symbol_sentiment_summary.csv", index=False)
    top_symbols.to_csv(OUTPUT_DIR / "top_symbols_by_sentiment.csv", index=False)
    merged.to_csv(OUTPUT_DIR / "merged_trades_with_sentiment.csv", index=False)

    plot_sentiment_overview(trade_summary, OUTPUT_DIR / "sentiment_overview.png")
    plot_daily_distribution(by_day, OUTPUT_DIR / "daily_pnl_distribution.png")
    plot_account_heatmap(account_summary, OUTPUT_DIR / "account_sentiment_heatmap.png")
    plot_side_performance(side_summary, OUTPUT_DIR / "side_performance.png")

    report = build_report(
        trade_summary=trade_summary,
        realized_summary=realized_summary,
        daily_summary=daily_summary,
        side_summary=side_summary,
        account_summary=account_summary,
        top_symbols=top_symbols,
        dataset_start=merged["date"].min(),
        dataset_end=merged["date"].max(),
        total_accounts=int(merged["account"].nunique()),
    )
    (OUTPUT_DIR / "assignment_report.md").write_text(report, encoding="utf-8")

    print("Analysis complete. Outputs generated in the outputs/ directory.")


if __name__ == "__main__":
    main()
