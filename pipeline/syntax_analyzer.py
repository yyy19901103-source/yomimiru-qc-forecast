"""
pipeline/syntax_analyzer.py
spaCy (高速) + Stanza (高精度) で詰まり箇所の文法的特徴を分析する

分析対象: Pause.word_after (詰まった直後の単語) を中心に構文情報を付与する
"""
from __future__ import annotations

import re
import unicodedata
from typing import Optional

import streamlit as st

import config
from pipeline.pause_detector import Pause
from pipeline.transcriber import TranscriptResult


# ── 漢字判定ユーティリティ ────────────────────────────────────────────────────

_KANJI_RANGE = re.compile(r'[\u4e00-\u9fff\u3400-\u4dbf]')


def count_kanji_run(text: str) -> int:
    """text 内の最大連続漢字数を返す"""
    if not text:
        return 0
    max_run = cur_run = 0
    for ch in text:
        if _KANJI_RANGE.match(ch):
            cur_run += 1
            max_run = max(max_run, cur_run)
        else:
            cur_run = 0
    return max_run


def _syntax_category(pos: str, dep: str, word: str) -> str:
    """Universal POS + 依存ラベル → 日本語カテゴリ名"""
    kanji_run = count_kanji_run(word or "")
    if kanji_run >= config.KANJI_RUN_THRESHOLD:
        return "難読漢字"
    return config.SYNTAX_CATEGORIES.get(pos, "その他")


# ── spaCy モデルロード ────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="spaCy モデルを読み込んでいます…")
def _load_spacy(model_name: str):
    import spacy
    try:
        return spacy.load(model_name)
    except OSError:
        # モデル未インストール時の案内
        raise RuntimeError(
            f"spaCy モデル '{model_name}' が見つかりません。\n"
            f"  python -m spacy download {model_name}\n"
            "を実行してください。"
        )


def load_spacy(model_name: Optional[str] = None):
    return _load_spacy(model_name or config.SPACY_MODEL)


# ── Stanza モデルロード ───────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Stanza モデルを読み込んでいます…")
def _load_stanza(lang: str):
    import stanza
    try:
        return stanza.Pipeline(lang, processors="tokenize,pos,depparse",
                               tokenize_pretokenized=False, verbose=False)
    except Exception:
        stanza.download(lang, verbose=False)
        return stanza.Pipeline(lang, processors="tokenize,pos,depparse",
                               tokenize_pretokenized=False, verbose=False)


def load_stanza(lang: Optional[str] = None):
    return _load_stanza(lang or config.STANZA_LANG)


# ── 文脈テキスト抽出 ──────────────────────────────────────────────────────────

def _context_text(words, pause: Pause, window: int = 8) -> str:
    """Pause の前後 window 単語を連結してコンテキスト文を返す"""
    i = pause.word_after_idx
    start = max(0, i - window)
    end   = min(len(words), i + window + 1)
    return "".join(w.word for w in words[start:end])


# ── spaCy による高速分析 ──────────────────────────────────────────────────────

def _analyze_with_spacy(nlp, context: str, target_word: str) -> tuple[str, str]:
    """
    Returns (pos_tag, dep_label) for the token closest to target_word.
    """
    doc = nlp(context)
    # target_word を含むトークンを先頭一致で検索
    for token in doc:
        if target_word and target_word.strip() in token.text:
            return token.pos_, token.dep_
    # 見つからなければ先頭トークン
    if doc:
        return doc[0].pos_, doc[0].dep_
    return "X", "dep"


# ── Stanza による精密分析 ─────────────────────────────────────────────────────

def _analyze_with_stanza(nlp_stanza, context: str, target_word: str) -> tuple[str, str]:
    doc = nlp_stanza(context)
    for sent in doc.sentences:
        for word in sent.words:
            if target_word and target_word.strip() in word.text:
                return word.upos, word.deprel
    if doc.sentences and doc.sentences[0].words:
        w = doc.sentences[0].words[0]
        return w.upos, w.deprel
    return "X", "dep"


# ── メイン API ────────────────────────────────────────────────────────────────

def analyze_stumbles(
    pauses: list[Pause],
    transcript: TranscriptResult,
    nlp_spacy=None,
    nlp_stanza=None,
    use_stanza: bool = False,
) -> list[Pause]:
    """
    is_anomaly=True の Pause に対して spaCy / Stanza で構文情報を付与する。
    非異常のポーズにも pos_tag, dep_label, syntax_category を付与して
    Pareto 分析に利用できるようにする。

    Parameters
    ----------
    pauses       : anomaly_detector.detect_anomalies() 出力
    transcript   : TranscriptResult
    nlp_spacy    : spaCy モデル (None の場合は自動ロード)
    nlp_stanza   : Stanza Pipeline (None かつ use_stanza=True の場合は自動ロード)
    use_stanza   : True の場合、異常ポーズに Stanza も適用 (低速だが高精度)

    Returns
    -------
    list[Pause]  — 構文情報が付与された Pause リスト
    """
    if not pauses:
        return pauses

    if nlp_spacy is None:
        nlp_spacy = load_spacy()

    if use_stanza and nlp_stanza is None:
        nlp_stanza = load_stanza()

    words = transcript.words

    for pause in pauses:
        if not pause.word_after:
            pause.pos_tag = "X"
            pause.dep_label = "dep"
            pause.syntax_category = "その他"
            pause.kanji_run_len = 0
            continue

        context = _context_text(words, pause)

        if use_stanza and pause.is_anomaly and nlp_stanza is not None:
            pos, dep = _analyze_with_stanza(nlp_stanza, context, pause.word_after)
        else:
            pos, dep = _analyze_with_spacy(nlp_spacy, context, pause.word_after)

        kanji_run = count_kanji_run(pause.word_after)
        category  = _syntax_category(pos, dep, pause.word_after)

        pause.pos_tag         = pos
        pause.dep_label       = dep
        pause.syntax_category = category
        pause.kanji_run_len   = kanji_run

    return pauses


# ── カテゴリ集計 (Pareto 用) ──────────────────────────────────────────────────

def category_counts(pauses: list[Pause], anomaly_only: bool = True) -> dict[str, int]:
    """syntax_category ごとのカウントを dict で返す"""
    counts: dict[str, int] = {}
    for p in pauses:
        if anomaly_only and not p.is_anomaly:
            continue
        cat = p.syntax_category or "その他"
        counts[cat] = counts.get(cat, 0) + 1
    return dict(sorted(counts.items(), key=lambda x: -x[1]))
