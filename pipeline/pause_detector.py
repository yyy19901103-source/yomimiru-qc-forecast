"""
pipeline/pause_detector.py
単語間の無音区間を検出し、Pause オブジェクトのリストを返す
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

import config
from pipeline.transcriber import TranscriptResult, WordToken


@dataclass
class Pause:
    """2 単語間の無音区間"""
    idx: int                    # pauses リスト内の番号
    gap_start_s: float          # 直前単語の end
    gap_end_s: float            # 直後単語の start
    gap_duration_ms: float      # ミリ秒
    word_before: Optional[str]  # 直前の単語テキスト
    word_after: Optional[str]   # 直後の単語テキスト
    word_before_idx: int        # words リスト内のインデックス
    word_after_idx: int

    # 後段で付与されるフィールド
    is_anomaly: bool = False
    anomaly_score: float = 0.0
    pos_tag: Optional[str] = None
    dep_label: Optional[str] = None
    syntax_category: Optional[str] = None
    kanji_run_len: Optional[int] = None

    @property
    def gap_duration_s(self) -> float:
        return self.gap_duration_ms / 1000.0


@dataclass
class PauseStats:
    count: int
    mean_ms: float
    std_ms: float
    p50_ms: float
    p95_ms: float
    max_ms: float


def detect_pauses(transcript: TranscriptResult,
                  min_pause_s: float = config.MIN_PAUSE_S) -> list[Pause]:
    """
    単語リストから、min_pause_s 以上の無音区間を検出して返す。

    Parameters
    ----------
    transcript : TranscriptResult
    min_pause_s : float
        この秒数以上の無音をポーズと見なす

    Returns
    -------
    list[Pause]
    """
    words = transcript.words
    pauses: list[Pause] = []

    for i in range(len(words) - 1):
        w_cur = words[i]
        w_nxt = words[i + 1]
        gap_s = w_nxt.start - w_cur.end

        if gap_s >= min_pause_s:
            pauses.append(Pause(
                idx=len(pauses),
                gap_start_s=round(w_cur.end, 4),
                gap_end_s=round(w_nxt.start, 4),
                gap_duration_ms=round(gap_s * 1000, 2),
                word_before=w_cur.word,
                word_after=w_nxt.word,
                word_before_idx=i,
                word_after_idx=i + 1,
            ))

    return pauses


def pause_stats(pauses: list[Pause]) -> Optional[PauseStats]:
    if not pauses:
        return None
    durations = np.array([p.gap_duration_ms for p in pauses])
    return PauseStats(
        count=len(pauses),
        mean_ms=float(np.mean(durations)),
        std_ms=float(np.std(durations)),
        p50_ms=float(np.percentile(durations, 50)),
        p95_ms=float(np.percentile(durations, 95)),
        max_ms=float(np.max(durations)),
    )


def build_feature_matrix(pauses: list[Pause],
                          transcript: TranscriptResult) -> np.ndarray:
    """
    Isolation Forest に渡す特徴量行列を構築する。

    特徴量 (各ポーズ 1 行):
    0. gap_duration_ms      — ポーズ長さ
    1. word_before_len      — 直前単語の文字数
    2. word_after_len       — 直後単語の文字数
    3. relative_position    — 全体の何割目か (0-1)
    4. log_gap              — log(gap_ms)
    """
    total_dur = transcript.duration_s or 1.0
    rows = []
    for p in pauses:
        rows.append([
            p.gap_duration_ms,
            len(p.word_before or ""),
            len(p.word_after or ""),
            p.gap_start_s / total_dur,
            float(np.log1p(p.gap_duration_ms)),
        ])
    return np.array(rows, dtype=float)
