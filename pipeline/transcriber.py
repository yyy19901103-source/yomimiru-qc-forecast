"""
pipeline/transcriber.py
Whisper を使って音声ファイルから単語単位のタイムスタンプを取得する
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import streamlit as st

import config


@dataclass
class WordToken:
    word: str
    start: float   # 秒
    end: float     # 秒

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class TranscriptResult:
    words: list[WordToken]
    full_text: str
    language: str
    duration_s: float          # 音声全体の長さ

    @property
    def total_words(self) -> int:
        return len(self.words)

    @property
    def wpm(self) -> float:
        if self.duration_s <= 0:
            return 0.0
        return self.total_words / (self.duration_s / 60.0)


# ── モデルキャッシュ (Streamlit 用) ─────────────────────────────────────────

@st.cache_resource(show_spinner="Whisper モデルを読み込んでいます…")
def _load_whisper(model_name: str):
    import whisper
    return whisper.load_model(model_name)


def load_model(model_name: Optional[str] = None):
    """Whisper モデルをロードして返す（キャッシュ済み）"""
    return _load_whisper(model_name or config.WHISPER_MODEL)


# ── 書き起こし ────────────────────────────────────────────────────────────────

def transcribe(audio_path: str | Path,
               model=None,
               language: str = config.WHISPER_LANGUAGE,
               model_name: str = config.WHISPER_MODEL) -> TranscriptResult:
    """
    音声ファイルを Whisper で書き起こし、単語単位のタイムスタンプを返す。

    Parameters
    ----------
    audio_path : str | Path
        音声ファイルパス (wav / mp3 / m4a など)
    model : Whisper model, optional
        ロード済みモデル。None の場合は自動ロード。
    language : str
        言語コード ("ja")
    model_name : str
        モデルサイズ (tiny / base / small / medium / large)

    Returns
    -------
    TranscriptResult
        単語トークン一覧 + メタ情報
    """
    if model is None:
        model = load_model(model_name)

    audio_path = str(audio_path)

    result = model.transcribe(
        audio_path,
        language=language,
        word_timestamps=True,
        verbose=False,
    )

    words: list[WordToken] = []
    for segment in result.get("segments", []):
        for w in segment.get("words", []):
            token = WordToken(
                word=w["word"].strip(),
                start=float(w["start"]),
                end=float(w["end"]),
            )
            if token.word:   # 空文字は除外
                words.append(token)

    # 音声全体の長さ = 最後の単語の終端
    duration_s = words[-1].end if words else 0.0

    return TranscriptResult(
        words=words,
        full_text=result.get("text", "").strip(),
        language=result.get("language", language),
        duration_s=duration_s,
    )


# ── デモ用ダミーデータ生成 ────────────────────────────────────────────────────

def make_demo_transcript(text: str, base_wpm: float = 90.0,
                          stumble_prob: float = 0.12) -> TranscriptResult:
    """
    実際の音声がなくても動作確認できるダミー TranscriptResult を生成する。
    text: 日本語テキスト (単語をスペースで区切るか、形態素で分割済みの想定)
    """
    import random
    import re

    random.seed(42)
    # 単純にスペース分割 (なければ1文字ずつ)
    tokens = text.split() if " " in text else list(text)
    tokens = [t for t in tokens if t.strip()]

    base_gap = 60.0 / base_wpm          # 平均単語間隔 (秒)
    words: list[WordToken] = []
    t = 0.0
    for tok in tokens:
        duration = base_gap * (0.5 + 0.5 * len(tok) / 4)
        # ランダムに詰まりを挿入
        if random.random() < stumble_prob:
            t += random.uniform(0.5, 2.5)   # 詰まり
        w = WordToken(word=tok, start=round(t, 3), end=round(t + duration, 3))
        words.append(w)
        t = w.end + random.uniform(0.05, 0.25)

    return TranscriptResult(
        words=words,
        full_text="".join(tokens),
        language="ja",
        duration_s=round(t, 2),
    )
