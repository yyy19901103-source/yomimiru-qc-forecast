"""
YomiMiru QC Forecast - アプリ全体の設定
"""
from pathlib import Path

# ── プロジェクトルート ─────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
SESSIONS_DIR = DATA_DIR / "sessions"
DB_PATH = DATA_DIR / "yomimiru.db"

# ── Whisper 設定 ──────────────────────────────
WHISPER_MODEL = "small"          # tiny / base / small / medium / large
WHISPER_LANGUAGE = "ja"          # 日本語固定

# ── ポーズ検出 ────────────────────────────────
MIN_PAUSE_S = 0.20               # この値以上の無音をポーズと見なす (秒)
LONG_PAUSE_S = 1.00              # この値以上は「完全停止」扱い

# ── Isolation Forest ─────────────────────────
IF_CONTAMINATION = 0.10          # 外れ値と見なす割合 (10%)
IF_N_ESTIMATORS = 100
IF_RANDOM_STATE = 42

# ── spaCy / Stanza ────────────────────────────
SPACY_MODEL = "ja_core_news_sm"  # 軽量モデル (lg が高精度)
STANZA_LANG = "ja"

# ── NeuralProphet 予測 ───────────────────────
FORECAST_DAYS = 14               # 予測期間 (日)
FORECAST_MIN_SESSIONS = 7        # 予測に必要な最低セッション数

# ── QC 管理図 ─────────────────────────────────
CONTROL_SIGMA = 3                # 管理限界 ±3σ
CONTROL_WARNING_SIGMA = 2        # 警告限界 ±2σ

# ── 詰まり分類ラベル (日本語) ─────────────────
SYNTAX_CATEGORIES = {
    "NOUN":    "名詞",
    "VERB":    "動詞",
    "ADJ":     "形容詞",
    "ADP":     "助詞",
    "PART":    "助詞",
    "CCONJ":   "接続詞",
    "SCONJ":   "接続詞",
    "NUM":     "数詞",
    "PROPN":   "固有名詞",
    "PUNCT":   "句読点",
    "X":       "未知語",
    "OTHER":   "その他",
}

# 漢字連続度判定しきい値
KANJI_RUN_THRESHOLD = 3          # 連続漢字数がこれ以上で「難読漢字」扱い

# ── 可視化 ───────────────────────────────────
CHART_COLORS = {
    "normal":  "#4A90D9",
    "warning": "#F5A623",
    "anomaly": "#D0021B",
    "ucl":     "#D0021B",
    "lcl":     "#D0021B",
    "mean":    "#7ED321",
    "forecast":"#9B59B6",
}
PLOTLY_TEMPLATE = "plotly_white"

# ── Matplotlib 日本語フォント (Windows) ───────
MATPLOTLIB_FONT = "MS Gothic"    # フォールバック: Yu Gothic / Meiryo
