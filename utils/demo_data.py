"""
utils/demo_data.py
実際の音声なしでアプリを動作確認できるデモデータを生成する
"""
from __future__ import annotations

import random
from datetime import datetime, timedelta

import numpy as np

import database as db
from pipeline.transcriber import WordToken, TranscriptResult
from pipeline.pause_detector import Pause


# ── デモテキスト ──────────────────────────────────────────────────────────────

DEMO_TEXTS = [
    "むかし むかし ある ところ に おじいさん と おばあさん が いました",
    "ある 日 おじいさん は 山 へ しば かり に いき おばあさん は 川 へ せんたく に いき ました",
    "むかし ある 山里 に 貧しい 木こり が 住んで いました 彼 は 毎日 森 へ 出かけ 薪 を 集めて 村 で 売って いました",
    "春 の 風 が そっと 吹い て 桜 の 花びら が 舞い 散り まし た 子供たち は 広い 公園 で 元気 に 遊ん で い まし た",
    "科学 の 進歩 に より 私たち の 生活 は 大きく 変化 し まし た 特に 情報 通信 技術 の 発展 は 目覚ましい もの が あり ます",
]

DEMO_CHILD_NAMES = ["たろう", "はなこ", "けんた", "みさき", "ゆうと"]
DEMO_TEXT_NAMES  = ["ももたろう", "鶴の恩返し", "浦島太郎", "かぐや姫", "一寸法師"]


def _make_synthetic_transcript(tokens: list[str], wpm: float,
                                stumble_prob: float) -> TranscriptResult:
    rng = random.Random(None)
    np_rng = np.random.default_rng()

    base_gap = 60.0 / wpm
    words: list[WordToken] = []
    t = 0.0
    for tok in tokens:
        word_duration = base_gap * rng.uniform(0.4, 0.8)
        if rng.random() < stumble_prob:
            t += rng.uniform(0.4, 2.8)
        w = WordToken(word=tok, start=round(t, 3), end=round(t + word_duration, 3))
        words.append(w)
        t = w.end + rng.uniform(0.05, 0.20)

    return TranscriptResult(
        words=words,
        full_text="".join(tokens),
        language="ja",
        duration_s=round(t, 2),
    )


def generate_demo_sessions(
    child_name: str = "たろう",
    n_sessions: int = 20,
    start_date: datetime = None,
) -> list[int]:
    """
    n_sessions 分のデモセッションを DB に保存し、session id リストを返す。

    成長モデル:
    - WPM は セッションが進むにつれ緩やかに上昇 (成長効果)
    - 異常率はセッションが進むにつれ緩やかに低下
    """
    from pipeline.pause_detector import detect_pauses
    from pipeline.anomaly_detector import detect_anomalies
    from pipeline.syntax_analyzer import analyze_stumbles, load_spacy
    from qc.metrics import calculate_session_metrics

    if start_date is None:
        start_date = datetime.now() - timedelta(days=n_sessions + 5)

    session_ids = []
    rng = random.Random(42)

    # 試みだけで spaCy は省略 (デモ高速化)
    try:
        nlp = load_spacy()
        use_nlp = True
    except Exception:
        use_nlp = False

    for i in range(n_sessions):
        progress = i / max(n_sessions - 1, 1)      # 0 → 1
        wpm          = 70.0 + progress * 30.0 + rng.gauss(0, 5)
        stumble_prob = 0.20 - progress * 0.10 + rng.gauss(0, 0.02)
        stumble_prob = max(0.02, min(0.30, stumble_prob))

        text_idx = rng.randint(0, len(DEMO_TEXTS) - 1)
        tokens   = DEMO_TEXTS[text_idx].split()
        text_name = DEMO_TEXT_NAMES[text_idx]

        transcript = _make_synthetic_transcript(tokens, wpm, stumble_prob)
        pauses = detect_pauses(transcript)
        pauses = detect_anomalies(pauses, transcript)

        if use_nlp and pauses:
            pauses = analyze_stumbles(pauses, transcript, nlp_spacy=nlp)

        metrics = calculate_session_metrics(transcript, pauses)

        date = start_date + timedelta(days=i + rng.randint(0, 1))

        sid = db.save_session(
            metrics=metrics.to_dict(),
            stumbles=[{
                "gap_start_s":     p.gap_start_s,
                "gap_end_s":       p.gap_end_s,
                "gap_duration_ms": p.gap_duration_ms,
                "word_before":     p.word_before,
                "word_after":      p.word_after,
                "pos_tag":         p.pos_tag,
                "dep_label":       p.dep_label,
                "syntax_category": p.syntax_category,
                "kanji_run_len":   p.kanji_run_len,
                "is_anomaly":      p.is_anomaly,
                "anomaly_score":   p.anomaly_score,
            } for p in pauses],
            child_name=child_name,
            text_name=text_name,
            audio_filename=None,
            date=date,
            notes="デモデータ",
        )
        session_ids.append(sid)

    return session_ids
