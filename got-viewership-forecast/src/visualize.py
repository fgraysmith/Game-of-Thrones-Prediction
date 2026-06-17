import matplotlib
matplotlib.use("Agg")  # non-interactive backend — writes files without a display
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

OUTPUTS = Path(__file__).parent.parent / "outputs"
OUTPUTS.mkdir(exist_ok=True)


def chart_backtest(result_df: pd.DataFrame, mae_ridge: float, mae_naive: float) -> None:
    """Chart 1: actual vs LOOCV-predicted vs naive baseline per season."""
    fig, ax = plt.subplots(figsize=(10, 6))

    seasons = result_df["season"]
    ax.plot(seasons, result_df["avg_viewers_m"], "o-",
            label="Actual", linewidth=2, markersize=8, color="steelblue")
    ax.plot(seasons, result_df["loocv_pred"], "s--",
            label=f"Ridge LOOCV  (MAE = {mae_ridge:.2f} M)", linewidth=2, markersize=7, color="darkorange")
    ax.plot(seasons, result_df["naive_pred"], "^:",
            label=f"Naive baseline  (MAE = {mae_naive:.2f} M)", linewidth=2, markersize=7, color="forestgreen")

    ax.set_xlabel("Season", fontsize=12)
    ax.set_ylabel("Avg Viewers (millions, live+SD)", fontsize=12)
    ax.set_title(
        "Game of Thrones — LOOCV Backtest vs Naive Baseline\n"
        "(U.S. Nielsen live+same-day, season averages)",
        fontsize=13,
    )
    ax.set_xticks(seasons)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    # Call out Season 8's extrapolation overshoot
    s8_rows = result_df[result_df["season"] == 8]
    if not s8_rows.empty:
        s8 = s8_rows.iloc[0]
        ax.annotate(
            f"S8: predicted {s8['loocv_pred']:.1f} M\nvs actual {s8['avg_viewers_m']:.1f} M",
            xy=(8, s8["loocv_pred"]),
            xytext=(6.8, s8["loocv_pred"] + 1.8),
            arrowprops=dict(arrowstyle="->", color="darkorange"),
            fontsize=9,
            color="darkorange",
        )

    plt.tight_layout()
    out = OUTPUTS / "backtest_chart.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved {out}")


def chart_buzz(buzz_df: pd.DataFrame, seasons_df: pd.DataFrame) -> None:
    """Chart 2: pre-premiere search/pageview buzz with premiere dates annotated."""
    has_wiki = buzz_df["wiki_pageviews_mean"].notna().any()
    has_trends = buzz_df["trends_interest_mean"].notna().any()

    if not has_wiki and not has_trends:
        print("  No buzz data available — skipping buzz chart.")
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    ax2 = None

    if has_trends:
        trends_data = buzz_df.dropna(subset=["trends_interest_mean"])
        x_offset = -0.2 if has_wiki else 0
        ax.bar(
            trends_data["season"] + x_offset,
            trends_data["trends_interest_mean"],
            width=0.35,
            label="Google Trends interest (0–100)",
            color="darkorange",
            alpha=0.85,
        )
        ax.set_ylabel("Google Trends interest (0–100)", fontsize=10)

    if has_wiki:
        wiki_data = buzz_df.dropna(subset=["wiki_pageviews_mean"])
        ax2 = ax.twinx() if has_trends else ax
        x_offset = 0.2 if has_trends else 0
        ax2.bar(
            wiki_data["season"] + x_offset,
            wiki_data["wiki_pageviews_mean"] / 1000,
            width=0.35,
            label="Wikipedia daily pageviews (k)",
            color="cornflowerblue",
            alpha=0.85,
        )
        ylabel = "Wikipedia daily pageviews (thousands)"
        if has_trends:
            ax2.set_ylabel(ylabel, fontsize=10, color="cornflowerblue")
        else:
            ax2.set_ylabel(ylabel, fontsize=10)

    ax.set_xlabel("Season", fontsize=12)
    ax.set_title(
        "Game of Thrones — Pre-Premiere Buzz (30 days before each season premiere)",
        fontsize=13,
    )
    ax.set_xticks(range(1, 9))
    ax.grid(True, alpha=0.3, axis="y")

    # Combine legends from both axes
    handles, labels = ax.get_legend_handles_labels()
    if ax2 is not None and ax2 is not ax:
        h2, l2 = ax2.get_legend_handles_labels()
        handles += h2
        labels += l2
    ax.legend(handles, labels, fontsize=10)

    plt.tight_layout()
    out = OUTPUTS / "buzz_chart.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved {out}")
