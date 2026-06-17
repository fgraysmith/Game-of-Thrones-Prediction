#!/usr/bin/env python3
"""
End-to-end pipeline: GoT viewership forecasting demo.
Usage:  python run.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from build_features import load_raw, build_comparables
from model import run_backtest, FEATURES
from leading_indicators import build_buzz_features
from visualize import chart_backtest, chart_buzz


def main() -> None:
    print("=" * 62)
    print("  Game of Thrones Viewership Forecasting Demo")
    print("=" * 62)

    # ── 1. Comparables table ────────────────────────────────────────
    print("\n[1] Building comparables table...")
    raw = load_raw()
    feat_df = build_comparables(raw)
    print(feat_df[
        ["season", "avg_viewers_m", "lag1_avg_viewers", "lag1_finale_viewers",
         "days_since_prev_premiere", "episode_count_change"]
    ].to_string(index=False))

    # ── 2. LOOCV backtest ───────────────────────────────────────────
    print(f"\n[2] Ridge LOOCV backtest  (alpha=1.0, features={FEATURES})")
    bt = run_backtest(feat_df)
    result = bt["result_df"]

    print(f"\n  {'Season':>6}  {'Actual':>7}  {'Ridge':>7}  {'Naive':>7}"
          f"  {'|Ridge err|':>11}  {'|Naive err|':>11}")
    for _, row in result.iterrows():
        print(
            f"  {int(row['season']):>6}  {row['avg_viewers_m']:>7.2f}  "
            f"{row['loocv_pred']:>7.2f}  {row['naive_pred']:>7.2f}  "
            f"{abs(row['avg_viewers_m'] - row['loocv_pred']):>11.2f}  "
            f"{abs(row['avg_viewers_m'] - row['naive_pred']):>11.2f}"
        )

    mae_r, mae_n = bt["mae_ridge"], bt["mae_naive"]
    print(f"\n  MAE -- Ridge LOOCV:    {mae_r:.3f} M")
    print(f"  MAE -- Naive baseline: {mae_n:.3f} M")

    if mae_n <= mae_r:
        print(
            "\n  *** NOTE: the naive 'last season = next season' baseline"
            "\n      ties or beats the Ridge model. This is expected at N=7 and"
            "\n      is most pronounced at Season 8 (longest hiatus, fewest"
            "\n      episodes, final-season effects). See README for discussion."
        )

    # ── 3. Leading indicators ───────────────────────────────────────
    print("\n[3] Fetching pre-premiere buzz (live data)...")
    buzz = build_buzz_features(raw)
    print("\n  Buzz features by season:")
    print(buzz.to_string(index=False))

    merged = feat_df.merge(buzz, on="season", how="left")

    buzz_cols = [c for c in ("wiki_pageviews_mean", "trends_interest_mean")
                 if merged[c].notna().any()]

    if buzz_cols:
        buzz_subset = merged.dropna(subset=buzz_cols).copy()
        buzz_features = FEATURES + buzz_cols
        n = len(buzz_subset)
        print(f"\n[3b] Re-running LOOCV with buzz features on {n} seasons")
        print(f"     where data is available: {buzz_cols}")

        if n >= 3:
            bt2 = run_backtest(buzz_subset, buzz_features)
            print(f"  MAE -- Ridge+Buzz LOOCV: {bt2['mae_ridge']:.3f} M")
            print(f"  MAE -- Naive baseline:   {bt2['mae_naive']:.3f} M")
            print("  (Illustrative only -- very few data points.)")
        else:
            print(f"  Only {n} seasons with buzz data — too few for LOOCV, skipping.")
    else:
        print("\n  No buzz data retrieved — skipping buzz model variant.")

    # ── 4. Charts ───────────────────────────────────────────────────
    print("\n[4] Generating charts...")
    chart_backtest(result, mae_r, mae_n)
    chart_buzz(buzz, raw)

    print("\nDone. Charts saved to outputs/")
    print("=" * 62)


if __name__ == "__main__":
    main()
