#!/usr/bin/env bash
# YomiMiru QC Forecast — セットアップスクリプト
# 使い方: bash setup.sh

set -e
echo "=== YomiMiru QC Forecast セットアップ ==="

# 1. 依存パッケージのインストール
echo "[1/4] pip パッケージをインストール中..."
pip install -r requirements.txt

# 2. spaCy 日本語モデル
echo "[2/4] spaCy 日本語モデルをダウンロード中..."
python -m spacy download ja_core_news_sm

# 3. Stanza 日本語モデル
echo "[3/4] Stanza 日本語モデルをダウンロード中..."
python -c "import stanza; stanza.download('ja')"

# 4. データディレクトリ確認
echo "[4/4] データディレクトリを作成中..."
mkdir -p data/sessions

echo ""
echo "=== セットアップ完了！ ==="
echo "アプリを起動するには:"
echo "  streamlit run app.py"
echo ""
echo "NOTE: ffmpeg が未インストールの場合は別途インストールしてください。"
echo "  Windows: https://ffmpeg.org/download.html"
echo "  conda:   conda install ffmpeg"
