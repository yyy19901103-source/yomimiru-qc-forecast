"""
pipeline/forecaster.py
statsmodels Holt-Winters 指数平滑法で WPM・異常率の時系列予測を行う
(NeuralProphet は Python 3.13 / numpy 2.x 非対応のため代替)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

import config


@dataclass
class ForecastResult:
    metric: str
    history: pd.DataFrame    # ds, y
    forecast: pd.DataFrame   # ds, yhat1, yhat1_lower, yhat1_upper
    mae: float
    rmse: float


def _prepare_df(sessions: pd.DataFrame, metric: str) -> pd.DataFrame:
    df = sessions[["date", metric]].copy()
    df = df.rename(columns={"date": "ds", metric: "y"})
    df["ds"] = pd.to_datetime(df["ds"])
    df = df.dropna().sort_values("ds").reset_index(drop=True)
    df = df.groupby("ds", as_index=False)["y"].mean()
    return df


def forecast_metric(
    sessions: pd.DataFrame,
    metric: str = "wpm",
    periods: int = config.FORECAST_DAYS,
    min_sessions: int = config.FORECAST_MIN_SESSIONS,
) -> Optional[ForecastResult]:
    """
    Holt-Winters 指数平滑法で metric を予測する。

    Returns
    -------
    ForecastResult or None (データ不足)
    """
    if sessions is None or sessions.empty or len(sessions) < min_sessions:
        return None
    if metric not in sessions.columns:
        return None

    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    df = _prepare_df(sessions, metric)
    if len(df) < min_sessions:
        return None

    y = df["y"].values

    # トレンド有り・季節性なし (データ少量でも安定)
    try:
        model = ExponentialSmoothing(
            y,
            trend="add",
            seasonal=None,
            initialization_method="estimated",
        )
        fit = model.fit(optimized=True, remove_bias=True)
    except Exception:
        # フォールバック: 単純指数平滑
        model = ExponentialSmoothing(y, trend=None, seasonal=None)
        fit = model.fit(optimized=True)

    # 予測値
    forecast_vals = fit.forecast(periods)

    # 残差から予測区間を構築 (±1.645σ ≈ 90%)
    residuals = y - fit.fittedvalues
    sigma = float(np.std(residuals, ddof=1))
    z90 = 1.645

    last_date = df["ds"].max()
    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1), periods=periods, freq="D"
    )

    forecast_df = pd.DataFrame({
        "ds":           future_dates,
        "yhat1":        forecast_vals,
        "yhat1_lower":  forecast_vals - z90 * sigma,
        "yhat1_upper":  forecast_vals + z90 * sigma,
    })
    # anomaly_rate は 0 未満にならない
    if metric == "anomaly_rate":
        forecast_df["yhat1_lower"] = forecast_df["yhat1_lower"].clip(lower=0)
        forecast_df["yhat1"]       = forecast_df["yhat1"].clip(lower=0)

    # 学習誤差
    mae  = float(np.mean(np.abs(residuals)))
    rmse = float(np.sqrt(np.mean(residuals ** 2)))

    return ForecastResult(
        metric=metric,
        history=df,
        forecast=forecast_df,
        mae=mae,
        rmse=rmse,
    )


def forecast_all(sessions: pd.DataFrame) -> dict[str, Optional[ForecastResult]]:
    return {
        "wpm":          forecast_metric(sessions, "wpm"),
        "anomaly_rate": forecast_metric(sessions, "anomaly_rate"),
    }
