from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

FEATURES = ["lag1_avg_viewers", "season", "days_since_prev_premiere"]
TARGET = "avg_viewers_m"
RIDGE_ALPHA = 1.0


def loocv_predictions(df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    """Leave-one-out cross-validation with Ridge regression."""
    df = df.reset_index(drop=True)
    preds = []
    naive_preds = []

    for i in range(len(df)):
        train = df.drop(index=i)
        test = df.iloc[[i]]

        X_train = train[features].values
        y_train = train[TARGET].values
        X_test = test[features].values

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        model = Ridge(alpha=RIDGE_ALPHA)
        model.fit(X_train_s, y_train)
        preds.append(float(model.predict(X_test_s)[0]))

        # Naive baseline: predict last season's average
        naive_preds.append(float(test["lag1_avg_viewers"].values[0]))

    result = df[["season", TARGET, "lag1_avg_viewers"]].copy()
    result["loocv_pred"] = preds
    result["naive_pred"] = naive_preds
    return result


def compute_mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - predicted)))


def run_backtest(df: pd.DataFrame, features: Optional[List[str]] = None) -> dict:
    if features is None:
        features = FEATURES

    result = loocv_predictions(df, features)
    actual = result[TARGET].values

    return {
        "result_df": result,
        "mae_ridge": compute_mae(actual, result["loocv_pred"].values),
        "mae_naive": compute_mae(actual, result["naive_pred"].values),
        "features": features,
    }
