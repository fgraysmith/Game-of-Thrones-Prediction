# Viewership Forecasting Demo — Build Spec

## Goal

Build a small, well-documented data science project that demonstrates how to
forecast next-season TV viewership using only free, public data. This is a
portfolio/demo piece showcasing techniques applicable to a real forecasting
problem (e.g. predicting next-season viewership for a show like Pokémon),
using Game of Thrones as a free, fully-documented stand-in dataset.

Core techniques to demonstrate:
1. Building a "comparables" feature table from real-world scheduling/lifecycle data
2. Small-N regularized regression (you only get ~7 usable data points — don't pretend otherwise)
3. Leave-one-out backtesting against a naive baseline, and being honest when the fancy model doesn't win
4. A leading-indicator layer (pre-premiere search/pageview buzz) that nowcasts ahead of air date

This project runs with full internet access (unlike the sandboxed environment
the first draft was built in), so the leading-indicator layer should actually
fetch live data this time, not just stub it out.

## Show & Target Metric

**Show:** Game of Thrones, all 8 seasons (2011–2019)
**Target:** U.S. Nielsen live+same-day viewers per episode (millions), averaged per season

Use this specific metric, not HBO's later "gross audience across all
platforms" figures. HBO's PR shifted mid-run to touting multi-platform
numbers (DVR + HBO GO + reruns) that are not comparable season-over-season —
a structural-break trap. Live+SD Nielsen is the one metric reported
consistently, on the same basis, for all 73 episodes across all 8 seasons.

## Verified Data — use exactly these numbers (already sourced from Wikipedia's
"List of Game of Thrones episodes," which cites Nielsen Media Research / TV
by the Numbers for every episode). Do not re-derive or re-scrape these.

| season | premiere_date | episodes | avg_viewers_m | premiere_viewers_m | finale_viewers_m |
|---|---|---|---|---|---|
| 1 | 2011-04-17 | 10 | 2.52 | 2.22 | 3.04 |
| 2 | 2012-04-01 | 10 | 3.80 | 3.86 | 4.20 |
| 3 | 2013-03-31 | 10 | 4.97 | 4.37 | 5.39 |
| 4 | 2014-04-06 | 10 | 6.84 | 6.64 | 7.09 |
| 5 | 2015-04-12 | 10 | 6.88 | 8.00 | 8.11 |
| 6 | 2016-04-24 | 10 | 7.69 | 7.94 | 8.89 |
| 7 | 2017-07-16 | 7 | 10.26 | 10.11 | 12.07 |
| 8 | 2019-04-14 | 6 | 11.99 | 11.76 | 13.61 |

## Pipeline Requirements

### 1. Comparables table

From the data above, derive (no data leakage — every feature must be known
*before* the season in question aired):
- `days_since_prev_premiere` (gap between this premiere and the last one)
- `lag1_avg_viewers`, `lag1_finale_viewers` (previous season's results)
- `episode_count_change` (episodes this season minus episodes last season)

### 2. Small-N model + leave-one-out backtest

- N = 7 usable rows once lagged (season 1 has no lag feature). Don't fit
  anything beyond 2–3 regularized features. Use `Ridge` regression
  (alpha around 1.0 is a reasonable default; feel free to note sensitivity).
- Features: `lag1_avg_viewers`, `season`, `days_since_prev_premiere`
- Validate with leave-one-out cross-validation (refit excluding each season,
  predict that season, repeat).
- **Always compare against a naive "next season = last season's average"
  baseline.** Report MAE for both. Do not hide it if the naive baseline ties
  or beats the regression — that's an expected and important result given
  N=7, especially around Season 8 (longest hiatus in the show's history,
  shortest episode count, final season) which the model will likely
  over-extrapolate on. Call this out explicitly in the README, it's the
  most instructive part of the whole demo.

### 3. Leading-indicator layer (live data — actually fetch this time)

Build a "pre-premiere buzz" feature using one or both of:

**Wikipedia pageviews API** (free, no key required):
```
https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/all-agents/Game_of_Thrones/daily/{start}/{end}
```
Coverage starts **July 2015** — this only works for Seasons 6, 7, and 8
premieres. Seasons 1–5 simply have no pageview data available; don't fudge
it, just note the limitation in the README as a real-world example of a free
data source having a hard coverage window you have to design around.

**Google Trends** (free, via the `pytrends` library) — fuller historical
coverage, so this can cover more seasons than the Wikipedia API can. Use
search interest for "Game of Thrones" in the 30 days before each premiere as
a momentum feature.

For whichever seasons have leading-indicator data available, refit the Ridge
model with the pre-premiere buzz feature added and compare LOOCV MAE against
the lifecycle-only model from step 2. With so few data points this is
illustrative more than conclusive — say so.

### 4. Visualization

- Chart 1: actual vs. LOOCV-predicted vs. naive-baseline average viewership
  per season (line chart, all 8 seasons on the x-axis)
- Chart 2 (optional but nice): pre-premiere pageviews or search interest
  over time, annotated with premiere dates, for the seasons where that data
  exists

### 5. README

Write a short README.md covering: what this is, the metric and why it was
chosen over alternatives, the comparables features, backtest results
(including the naive baseline comparison — don't bury Season 8's bad
extrapolation), the leading-indicator results, and an explicit "Limitations"
section (small N, the HBO metric-switching issue, the July 2015 pageview
coverage cutoff).

## Deliverables / Suggested File Structure

```
got-viewership-forecast/
├── README.md
├── requirements.txt          # pandas, numpy, scikit-learn, matplotlib, requests, pytrends
├── data/
│   └── got_seasons.csv       # the verified table above
├── src/
│   ├── build_features.py     # comparables table construction
│   ├── model.py               # Ridge + LOOCV backtest vs naive baseline
│   ├── leading_indicators.py  # live Wikipedia pageviews / Google Trends fetch
│   └── visualize.py
├── outputs/
│   ├── backtest_chart.png
│   └── buzz_chart.png
└── run.py                     # end-to-end entry point
```

## Acceptance Criteria

- `python run.py` executes the full pipeline end to end with no manual steps
- Console output clearly shows the comparables table, LOOCV predictions vs.
  actuals vs. naive baseline, and MAE for both
- At least one leading-indicator feature is fetched live (not hardcoded) and
  incorporated into a second model variant
- Both charts are generated and saved
- README is complete per section 5 above, including the honest discussion of
  where the regression underperforms the naive baseline

## Notes for Claude Code

- The Game of Thrones data table above is already verified — use it as-is,
  don't re-scrape Wikipedia for it.
- Handle missing leading-indicator data gracefully (seasons 1–5 won't have
  Wikipedia pageview coverage; that's expected, not a bug).
- Keep modules small and readable over clever — this is a teaching artifact,
  not production code.
- Stretch idea (optional, not required): the same pipeline structure could
  be re-run on a movie franchise's box office numbers (a cleaner real-money
  target variable) — worth a one-line mention in the README as a possible
  extension, no need to build it now.