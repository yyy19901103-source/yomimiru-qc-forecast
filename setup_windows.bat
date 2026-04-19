@echo off
REM YomiMiru QC Forecast — Windows セットアップ
REM 使い方: setup_windows.bat をダブルクリック or コマンドプロンプトで実行

echo === YomiMiru QC Forecast セットアップ ===

echo [1/4] pip パッケージをインストール中...
pip install -r requirements.txt
if errorlevel 1 goto :error

echo [2/4] spaCy 日本語モデルをダウンロード中...
python -m spacy download ja_core_news_sm
if errorlevel 1 goto :error

echo [3/4] Stanza 日本語モデルをダウンロード中...
python -c "import stanza; stanza.download('ja')"
if errorlevel 1 goto :error

echo [4/4] データディレクトリを作成中...
if not exist data\sessions mkdir data\sessions

echo.
echo === セットアップ完了！ ===
echo アプリを起動するには:
echo   streamlit run app.py
echo.
echo NOTE: ffmpeg が未インストールの場合は以下からインストールしてください
echo   https://ffmpeg.org/download.html
pause
goto :eof

:error
echo.
echo !!! エラーが発生しました。エラーメッセージを確認してください。
pause
