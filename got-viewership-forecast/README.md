# Game of Thrones Viewership Forecasting Demo

A small, documented data science project demonstrating how to forecast next-season TV
viewership using only free, public data. Game of Thrones serves as a fully-documented
stand-in dataset; the same pipeline structure is directly applicable to any show or
franchise where comparable historical data exists (see *Possible Extensions* below).

---

## What This Is

The goal is to show the realistic mechanics of a TV viewership forecast, including the
parts that are often glossed over in portfolio projects:

- How to build a "comparables" feature table without leaking future data
- How small-N regularized regression actually behaves (N = 7 usable seasons)
- How an honest leave-one-out backtest compares against the simplest possible baseline
- How a leading-indicator layer (pre-premiere search/pageview buzz) can be added when
  real-time data is available — and what to do when it isn't

---

## Target Metric

**U.S. Nielsen live+same-day viewers per episode, averaged per season.**

This is the right metric for season-over-season comparison, not the multi-platform
"gross audience" figures HBO began publishing around Season 5. HBO's PR shift to
DVR + HBO GO + rerun aggregates introduced a structural break: those numbers are
not on the same basis as the earlier seasons and cannot be compared directly.
Live+SD Nielsen is reported consistently, on the same methodology, for all 73
episodes across all 8 seasons.

---

## Pipeline

### 1. Comparables Features

Built strictly from prior-season data (no leakage):

| Feature | Description |
|---|---|
| `lag1_avg_viewers` | Previous season's average viewership |
| `lag1_finale_viewers` | Previous season's finale viewership (momentum signal) |
| `days_since_prev_premiere` | Gap between this premiere and the last one |
| `episode_count_change` | Episodes this season minus episodes last season |

Season 1 has no lag features and is dropped. Usable N = 7.

### 2. Small-N Model + Backtest

Ridge regression (alpha = 1.0) with features: `lag1_avg_viewers`, `season`,
`days_since_prev_premiere`. Validated with leave-one-out cross-validation (LOO-CV):
refit the model excluding each season, predict that season, repeat.

**Naive baseline:** predict next season = last season's average. This is the bar
the regression has to beat.

#### Backtest Results

| Season | Actual | Ridge pred | Naive pred | \|Ridge err\| | \|Naive err\| |
|---|---|---|---|---|---|
| 2  |  3.80 |  4.37 | 2.52 | 0.57 | 1.28 |
| 3  |  4.97 |  5.33 | 3.80 | 0.36 | 1.17 |
| 4  |  6.84 |  6.10 | 4.97 | 0.74 | 1.87 |
| 5  |  6.88 |  7.59 | 6.84 | 0.71 | 0.04 |
| 6  |  7.69 |  8.16 | 6.88 | 0.47 | 0.81 |
| 7  | 10.26 |  8.97 | 7.69 | 1.29 | 2.57 |
| 8  | 11.99 | 15.79 | 10.26 | **3.80** | 1.73 |

**MAE — Ridge LOOCV: 1.134 M  |  Naive baseline: 1.353 M**

Ridge edges out the naive baseline on overall MAE (1.13 M vs 1.35 M), but this
margin is not meaningful at N = 7. The more important story is Season 8.

#### Key Finding: Season 8 Extrapolation

**With N = 7, overall MAE numbers can mislead.** Ridge beats naive in aggregate
because it tracks the growth trend better in the middle seasons. But look at
Season 8: Ridge predicts **15.79 M** against an actual **11.99 M** — a 3.80 M
overshoot, the largest single-season error in the backtest. The naive baseline
misses by only 1.73 M.

The breakdown is worst at **Season 8**, and this is worth understanding:

- Season 8 had the longest hiatus in the show's history (21 months vs. the
  typical 12)
- It had the fewest episodes of any season (6)
- It was the series finale, which drives extraordinary viewership regardless of
  the linear trend

The Ridge model, trained on 7 seasons of steep growth, extrapolates the trend
and projects viewership far above what actually happened. Three compounding
factors drove Season 8 below the trendline: the longest hiatus in the show's
history (21 months, reflected in `days_since_prev_premiere = 637`), the shortest
season (6 episodes — less time to build up average viewership), and the reality
that a series finale attracts a different audience dynamic than a renewal season.
The naive guess of "last season's average" is closer to the truth because the
trend simply could not continue at that slope. This is the kind of edge case a
real forecasting system handles with a qualitative override, not more features.

### 3. Leading-Indicator Layer (Live Data)

Pre-premiere "buzz" is captured from two free sources:

**Wikipedia pageviews API** — mean daily pageviews for the "Game of Thrones"
article in the 30 days before each premiere. Coverage starts July 2015, so only
Seasons 6, 7, and 8 premieres fall inside the window. Seasons 1–5 have no wiki
pageview data; this is a hard coverage limitation of the source, not a data
processing choice.

**Google Trends** (`pytrends`) — mean search interest index (0–100) for
"Game of Thrones" in the US in the 30 days before each premiere. Trends has
broader historical coverage, so more seasons may be represented.

Where both sources have data, the Ridge model is refit with the buzz features
added and LOO-CV MAE is reported.

**Buzz model results (Seasons 6–8 only):**
- Ridge + Buzz LOOCV MAE: 3.23 M
- Naive baseline MAE: 1.70 M

The buzz model *hurts* here. With only 3 seasons to fit on, adding two extra
features makes the Ridge estimator highly unstable — a textbook small-N
overfitting outcome. The right lesson is not that buzz data is useless, but
that you need considerably more comparable seasons before extra features can
help rather than hurt. This comparison is **illustrative, not conclusive** —
the mechanism is demonstrated even if the result goes the wrong way.

---

## Running the Pipeline

```bash
pip install -r requirements.txt
python run.py
```

Output:
- Console table: comparables, LOOCV predictions, MAE comparison
- `outputs/backtest_chart.png` — actual vs Ridge vs naive baseline per season
- `outputs/buzz_chart.png` — pre-premiere pageviews/search interest by season

---

## Limitations

**Small sample (N = 7).** Any 3-feature regression on 7 points is fragile.
Parameter estimates are unstable, and LOO-CV with N = 7 means each fold trains
on only 6 observations. Ridge regularization helps, but the honest conclusion is
that this sample is too small to draw strong conclusions about feature importance.
The demo is about the pipeline, not the coefficients.

**HBO metric-switching.** HBO began releasing multi-platform audience aggregates
(DVR + streaming + reruns) starting around Season 5. These numbers are much larger
than live+SD Nielsen and are not comparable season-over-season. Using them would
create a false structural break in the training data. Live+SD Nielsen is the only
consistent series and is used exclusively here.

**Wikipedia pageview coverage window.** The Wikimedia pageviews API only covers
July 2015 onwards. This means Seasons 1–5 (premieres 2011–2015) have no pageview
data available from this source. The gap is documented, not filled with zeroes or
imputed values.

**Google Trends rate limiting.** The unofficial Trends API (`pytrends`) can return
429 errors under heavy use. The pipeline handles this gracefully and falls back to
`None` for affected seasons rather than failing.

**No causal identification.** The model finds correlations in a tiny historical
window for a single show. It does not identify which drivers *caused* viewership
growth and should not be used for causal inference.

---

## Possible Extensions

The same pipeline structure — comparables table, small-N Ridge with LOO-CV,
leading-indicator layer — maps directly onto movie franchise box office prediction,
where opening-weekend revenue is a cleaner real-money target variable with more
comparable historical observations available.
