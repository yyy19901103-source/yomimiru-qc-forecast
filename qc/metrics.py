"""
qc/metrics.py
品質管理 (QC) 指標の計算

Shewhart 管理図の UCL/LCL 計算、セッション指標の集計など
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

import config
from pipeline.pause_detector import Pause, pause_stats
from pipeline.transcriber import TranscriptResult


@dataclass
class SessionMetrics:
    total_words: int
    duration_s: float
    wpm: float
    pause_count: int
    stumble_count: int     # is_anomaly=True の数
    anomaly_rate: float    # stumble / pause
    avg_gap_ms: float
    p95_gap_ms: float

    def to_dict(self) -> dict:
        return {
            "total_words":   self.total_words,
            "duration_s":    self.duration_s,
            "wpm":           self.wpm,
            "pause_count":   self.pause_count,
            "stumble_count": self.stumble_count,
            "anomaly_rate":  self.anomaly_rate,
            "avg_gap_ms":    self.avg_gap_ms,
            "p95_gap_ms":    self.p95_gap_ms,
        }


def calculate_session_metrics(
    transcript: TranscriptResult,
    pauses: list[Pause],
) -> SessionMetrics:
    """TranscriptResult + Pause リストからセッション指標を計算する"""
    stats = pause_stats(pauses)
    stumble_count = sum(1 for p in pauses if p.is_anomaly)

    return SessionMetrics(
        total_words=transcript.total_words,
        duration_s=transcript.duration_s,
        wpm=transcript.wpm,
        pause_count=len(pauses),
        stumble_count=stumble_count,
        anomaly_rate=(stumble_count / len(pauses)) if pauses else 0.0,
        avg_gap_ms=stats.mean_ms if stats else 0.0,
        p95_gap_ms=stats.p95_ms if stats else 0.0,
    )


# ── Shewhart 管理図パラメータ ─────────────────────────────────────────────────

@dataclass
class ControlLimits:
    mean: float
    ucl: float     # Upper Control Limit  (+3σ)
    lcl: float     # Lower Control Limit  (-3σ, min 0)
    uwl: float     # Upper Warning Limit  (+2σ)
    lwl: float     # Lower Warning Limit  (-2σ)
    std: float


def compute_control_limits(
    series: pd.Series,
    sigma: int = config.CONTROL_SIGMA,
) -> Optional[ControlLimits]:
    """
    1 次元時系列から Shewhart ± sigma σ 管理限界を計算する。
    外れ値を除いた「安定工程」部分の平均・標準偏差を使用する (Winsorize 版)。
    """
    vals = series.dropna().values
    if len(vals) < 3:
        return None

    # 両端 5% を除外して基準値を計算 (外れ値に強い)
    p5, p95 = np.percentile(vals, [5, 95])
    core = vals[(vals >= p5) & (vals <= p95)]
    if len(core) < 2:
        core = vals

    mean = float(np.mean(core))
    std  = float(np.std(core, ddof=1))

    return ControlLimits(
        mean=mean,
        ucl=mean + sigma * std,
        lcl=max(0.0, mean - sigma * std),
        uwl=mean + (sigma - 1) * std,
        lwl=max(0.0, mean - (sigma - 1) * std),
        std=std,
    )


def flag_out_of_control(sessions: pd.DataFrame, metric: str) -> pd.DataFrame:
    """
    sessions DataFrame に ooc_{metric} (out-of-control) 列を追加して返す。
    UCL / LCL を超えた点を True にする。
    """
    if sessions.empty or metric not in sessions.columns:
        return sessions

    limits = compute_control_limits(sessions[metric])
    if limits is None:
        sessions[f"ooc_{metric}"] = False
        return sessions

    sessions = sessions.copy()
    sessions[f"ooc_{metric}"] = (
        (sessions[metric] > limits.ucl) | (sessions[metric] < limits.lcl)
    )
    return sessions


# ── 成長スコア ───────────────────────────────────────────────────────────────

def growth_score(sessions: pd.DataFrame) -> Optional[dict]:
    """
    直近 n セッションの WPM 傾向から「成長スコア」を算出する。
    線形回帰の傾きを正規化して 0-100 のスコアに変換。
    """
    if sessions is None or len(sessions) < 3:
        return None

    df = sessions.sort_values("date").tail(14)
    x = np.arange(len(df))
    y_wpm = df["wpm"].values
    y_err = df["anomaly_rate"].values

    # 最小二乗回帰
    wpm_slope = float(np.polyfit(x, y_wpm, 1)[0])        # + は成長
    err_slope = float(np.polyfit(x, y_err, 1)[0])        # - は改善

    # スコア: WPM 上昇 + 異常率低下 → 高スコア
    raw_score = wpm_slope * 2.0 - err_slope * 100.0
    score = float(np.clip(50 + raw_score * 5, 0, 100))   # 50 を基準に 0-100

    return {
        "score":      round(score, 1),
        "wpm_slope":  round(wpm_slope, 2),
        "err_slope":  round(err_slope, 4),
        "trend":      "成長" if wpm_slope > 0.5 else ("維持" if wpm_slope > -0.5 else "停滞"),
    }
