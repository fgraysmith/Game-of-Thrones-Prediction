import pandas as pd
from pathlib import Path

DATA_PATH = Path(__file__).parent.parent / "data" / "got_seasons.csv"


def load_raw() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH, parse_dates=["premiere_date"])


def build_comparables(df: pd.DataFrame) -> pd.DataFrame:
    """Build lag features from the raw season table.

    All features are derived strictly from prior seasons to avoid data leakage.
    Season 1 has no lag data and is dropped — usable N = 7.
    """
    df = df.copy().sort_values("season").reset_index(drop=True)

    df["lag1_avg_viewers"] = df["avg_viewers_m"].shift(1)
    df["lag1_finale_viewers"] = df["finale_viewers_m"].shift(1)
    df["days_since_prev_premiere"] = (
        df["premiere_date"] - df["premiere_date"].shift(1)
    ).dt.days
    df["episode_count_change"] = df["episodes"] - df["episodes"].shift(1)

    # Drop season 1 — no lag features available
    return df.dropna(subset=["lag1_avg_viewers"]).reset_index(drop=True)


if __name__ == "__main__":
    raw = load_raw()
    features = build_comparables(raw)
    print(features[["season", "avg_viewers_m", "lag1_avg_viewers",
                     "lag1_finale_viewers", "days_since_prev_premiere",
                     "episode_count_change"]].to_string(index=False))
