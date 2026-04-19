# 読み見る — YomiMiru QC Forecast

音読品質をAIで自動分析するStreamlitアプリ。

## 機能

1. **Whisper文字起こし**（日本語 small model）
2. **ポーズ検出**（200ms以上の無音を自動抽出）
3. **Isolation Forest異常検知**（統計的に異常な躓きを特定）
4. **spaCy/Stanza 構文分析**（品詞別の躓き傾向）
5. **NeuralProphet 14日成長予測**
6. **SQLite セッション永続化**

## セットアップ

```bash
pip install -r requirements.txt
python -m spacy download ja_core_news_sm
python -c "import stanza; stanza.download('ja')"
# ffmpeg を別途インストールが必要（音声デコード用）
```

## 起動

```bash
streamlit run app.py
```

## デプロイ推奨先

**Hugging Face Spaces** — Whisper/torch/ffmpeg 対応。Streamlit Community Cloud
は1GB制限のため、torch+whisperモデルのサイズで失敗する可能性あり。

## ライセンス

個人ポートフォリオ用途。
