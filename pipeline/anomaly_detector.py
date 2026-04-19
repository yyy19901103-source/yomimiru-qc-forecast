"""
pipeline/anomaly_detector.py
Isolation Forest でポーズの「異常度」を計算し、詰まりを検知する
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

import config
from pipeline.pause_detector import Pause, build_feature_matrix
from pipeline.transcriber import TranscriptResult


def detect_anomalies(
    pauses: list[Pause],
    transcript: TranscriptResult,
    contamination: float = config.IF_CONTAMINATION,
    n_estimators: int = config.IF_N_ESTIMATORS,
    random_state: int = config.IF_RANDOM_STATE,
) -> list[Pause]:
    """
    Isolation Forest で各ポーズの異常スコアを算出し、
    is_anomaly / anomaly_score を Pause オブジェクトに書き込んで返す。

    ポーズが 2 件未満の場合はすべて非異常として返す。

    Parameters
    ----------
    pauses       : detect_pauses() の出力
    transcript   : 元の TranscriptResult (特徴量計算に使用)
    contamination: 外れ値と見なす割合 (0–0.5)
    n_estimators : 木の本数
    random_state : 乱数シード

    Returns
    -------
    list[Pause]  — is_anomaly / anomaly_score が付与されたリスト (同一オブジェクト)
    """
    if len(pauses) < 2:
        return pauses

    X = build_feature_matrix(pauses, transcript)

    # RobustScaler でスケーリング (中央値・IQR ベース、外れ値に強い)
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)

    clf = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    clf.fit(X_scaled)

    # score_samples: 値が小さい(負)ほど外れ値
    scores = clf.score_samples(X_scaled)
    labels = clf.predict(X_scaled)   # -1: anomaly, 1: normal

    for pause, score, label in zip(pauses, scores, labels):
        pause.anomaly_score = float(score)
        pause.is_anomaly = (label == -1)

    return pauses


# ── セッションレベルの集計 ───────────────────────────────────────────────────

def session_anomaly_rate(pauses: list[Pause]) -> float:
    """異常ポーズ数 / 全ポーズ数 (ポーズ 0 件なら 0)"""
    if not pauses:
        return 0.0
    anomalies = sum(1 for p in pauses if p.is_anomaly)
    return anomalies / len(pauses)


def top_anomalies(pauses: list[Pause], n: int = 10) -> list[Pause]:
    """異常スコアが低い (外れ値度が高い) 上位 n 件"""
    return sorted(
        [p for p in pauses if p.is_anomaly],
        key=lambda p: p.anomaly_score,
    )[:n]
