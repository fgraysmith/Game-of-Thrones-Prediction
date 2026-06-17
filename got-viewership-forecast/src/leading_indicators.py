"""
Fetch pre-premiere "buzz" features from Wikipedia pageviews and Google Trends.

Wikipedia pageviews API coverage starts July 2015 → usable for Seasons 6, 7, 8.
Google Trends via pytrends has broader historical coverage.
"""

import time
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
import requests

WIKI_API = (
    "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
    "en.wikipedia/all-access/all-agents/Game_of_Thrones/daily/{start}/{end}"
)
WIKI_COVERAGE_START = datetime(2015, 7, 1)
PRE_WINDOW_DAYS = 30


def _date_str(dt: datetime) -> str:
    return dt.strftime("%Y%m%d")


def fetch_wiki_pageviews(premiere_date: datetime) -> Optional[float]:
    """Return mean daily pageviews in the 30 days before premiere_date.
    Returns None if the date falls before wiki coverage (July 2015).
    """
    start = premiere_date - timedelta(days=PRE_WINDOW_DAYS)
    end = premiere_date - timedelta(days=1)

    if start < WIKI_COVERAGE_START:
        return None

    url = WIKI_API.format(start=_date_str(start), end=_date_str(end))
    try:
        r = requests.get(
            url,
            headers={"User-Agent": "got-viewership-demo/1.0 (portfolio project)"},
            timeout=10,
        )
        r.raise_for_status()
        items = r.json().get("items", [])
        if not items:
            return None
        return float(sum(i["views"] for i in items) / len(items))
    except Exception as exc:
        print(f"    [wiki] Warning: {premiere_date.date()}: {exc}")
        return None


def fetch_google_trends(premiere_date: datetime) -> Optional[float]:
    """Return mean Google Trends search interest for 'Game of Thrones' in the
    30 days before premiere_date (0-100 scale). Returns None on any failure.
    """
    try:
        from pytrends.request import TrendReq
    except ImportError:
        print("    [trends] pytrends not installed — skipping Google Trends.")
        return None

    start = premiere_date - timedelta(days=PRE_WINDOW_DAYS)
    end = premiere_date - timedelta(days=1)
    timeframe = f"{start.strftime('%Y-%m-%d')} {end.strftime('%Y-%m-%d')}"

    try:
        pt = TrendReq(hl="en-US", tz=360)
        pt.build_payload(["Game of Thrones"], cat=0, timeframe=timeframe, geo="US")
        df = pt.interest_over_time()
        if df.empty or "Game of Thrones" not in df.columns:
            return None
        return float(df["Game of Thrones"].mean())
    except Exception as exc:
        print(f"    [trends] Warning: {premiere_date.date()}: {exc}")
        return None


def build_buzz_features(seasons_df: pd.DataFrame) -> pd.DataFrame:
    """For each season, fetch pre-premiere Wikipedia pageviews and Google Trends interest.
    Returns a DataFrame with columns: season, wiki_pageviews_mean, trends_interest_mean.
    """
    records = []
    for _, row in seasons_df.iterrows():
        premiere = pd.Timestamp(row["premiere_date"]).to_pydatetime()
        season = int(row["season"])

        print(f"  Season {season} ({premiere.date()}):")

        wiki = fetch_wiki_pageviews(premiere)
        print(f"    wiki_pageviews_mean    = {wiki}")

        time.sleep(1)  # be polite to the Trends API

        trends = fetch_google_trends(premiere)
        print(f"    trends_interest_mean   = {trends}")

        records.append({
            "season": season,
            "wiki_pageviews_mean": wiki,
            "trends_interest_mean": trends,
        })

    return pd.DataFrame(records)
