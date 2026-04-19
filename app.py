"""
YomiMiru QC Forecast — メインアプリ
起動: streamlit run app.py
"""
from __future__ import annotations

import os
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

# ── ページ設定 (必ず最初に) ───────────────────────────────────────────────────
st.set_page_config(
    page_title="YomiMiru QC Forecast",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded",
)

import config
import database as db
from pipeline.transcriber import TranscriptResult, make_demo_transcript
from pipeline.pause_detector import detect_pauses
from pipeline.anomaly_detector import detect_anomalies
from pipeline.syntax_analyzer import analyze_stumbles, load_spacy, category_counts
from pipeline.forecaster import forecast_all
from qc.metrics import calculate_session_metrics, growth_score, flag_out_of_control
from qc.charts import (
    control_chart, pareto_chart, pause_histogram,
    forecast_chart, dashboard_summary,
)

# DB 初期化
db.init_db()
config.SESSIONS_DIR.mkdir(parents=True, exist_ok=True)


# ── スタイル ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .metric-card {
    background: #f8f9fa; border-radius: 10px;
    padding: 1rem; text-align: center;
    border-left: 4px solid #4A90D9;
  }
  .metric-card h2 { margin: 0; font-size: 2rem; color: #4A90D9; }
  .metric-card p  { margin: 0; color: #666; font-size: 0.85rem; }
  .anomaly-card { border-left-color: #D0021B; }
  .anomaly-card h2 { color: #D0021B; }
  .warn-card    { border-left-color: #F5A623; }
  .warn-card h2 { color: #F5A623; }
  .good-card    { border-left-color: #7ED321; }
  .good-card h2 { color: #7ED321; }
</style>
""", unsafe_allow_html=True)


# ── サイドバー ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/reading.png", width=64)
    st.title("YomiMiru\nQC Forecast")
    st.caption("読み見る 品質予測")
    st.divider()

    page = st.radio(
        "ページ選択",
        ["📊 ダッシュボード", "🎙️ セッション分析", "🔍 詰まり詳細", "🔮 成長予測"],
        label_visibility="collapsed",
    )
    st.divider()

    children = db.list_children()
    if children:
        selected_child = st.selectbox("子ども選択", children)
    else:
        selected_child = None
        st.info("まだデータがありません。\n「セッション分析」からデータを追加してください。")

    st.divider()
    with st.expander("⚙️ 詳細設定"):
        whisper_model = st.selectbox(
            "Whisper モデル",
            ["tiny", "base", "small", "medium", "large"],
            index=2,
        )
        use_stanza = st.checkbox("Stanza 精密解析を使用", value=False,
                                  help="精度は上がりますが低速です")
        contamination = st.slider("IF 外れ値率", 0.05, 0.30, 0.10, 0.01)


# ════════════════════════════════════════════════════════════════════════════════
# ページ: ダッシュボード
# ════════════════════════════════════════════════════════════════════════════════

def page_dashboard():
    st.header("📊 読解品質ダッシュボード")

    if selected_child is None:
        st.warning("まだデータがありません。「セッション分析」タブから音読データを追加してください。")
        _demo_data_section()
        return

    sessions = db.load_sessions(selected_child)
    if sessions.empty:
        st.warning(f"「{selected_child}」のセッションデータがありません。")
        _demo_data_section()
        return

    sessions["date"] = pd.to_datetime(sessions["date"])
    latest = sessions.iloc[-1]

    # ── KPI カード ─────────────────────────────────────────────────────────────
    st.subheader(f"最新セッション — {latest['date'].strftime('%Y年%m月%d日')}")
    c1, c2, c3, c4 = st.columns(4)

    def _metric_html(val, label, card_class="metric-card"):
        return f'<div class="{card_class}"><h2>{val}</h2><p>{label}</p></div>'

    wpm_class = "good-card" if latest["wpm"] >= 90 else ("warn-card" if latest["wpm"] >= 60 else "anomaly-card")
    err_class = "good-card" if latest["anomaly_rate"] <= 0.1 else ("warn-card" if latest["anomaly_rate"] <= 0.2 else "anomaly-card")

    c1.markdown(_metric_html(f"{latest['wpm']:.1f}", "読速 (語/分)", wpm_class), unsafe_allow_html=True)
    c2.markdown(_metric_html(f"{latest['stumble_count']}", "詰まり件数", "anomaly-card" if latest["stumble_count"] > 5 else "metric-card"), unsafe_allow_html=True)
    c3.markdown(_metric_html(f"{latest['anomaly_rate']*100:.1f}%", "異常率", err_class), unsafe_allow_html=True)
    c4.markdown(_metric_html(f"{latest['avg_gap_ms']:.0f} ms", "平均ポーズ", "metric-card"), unsafe_allow_html=True)

    st.divider()

    # ── 成長スコア ──────────────────────────────────────────────────────────────
    gs = growth_score(sessions)
    if gs:
        score = gs["score"]
        trend = gs["trend"]
        color = "#7ED321" if score >= 60 else ("#F5A623" if score >= 40 else "#D0021B")
        st.subheader("成長スコア")
        col_sc, col_info = st.columns([1, 3])
        col_sc.markdown(
            f'<div style="text-align:center;font-size:3.5rem;color:{color};font-weight:bold;">{score:.0f}</div>'
            f'<div style="text-align:center;color:#666;">/100</div>',
            unsafe_allow_html=True,
        )
        col_info.markdown(
            f"**傾向: {trend}**\n\n"
            f"- WPM 増加傾向: `{gs['wpm_slope']:+.2f}` 語/分/セッション\n"
            f"- 異常率変化: `{gs['err_slope']:+.4f}` /セッション\n"
            f"  (マイナスは改善を意味します)"
        )
        st.divider()

    # ── 管理図 ──────────────────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs(["WPM 管理図", "異常率 管理図", "全指標サマリ"])
    with tab1:
        st.plotly_chart(control_chart(sessions, "wpm"), use_container_width=True)
    with tab2:
        st.plotly_chart(control_chart(sessions, "anomaly_rate", "Shewhart 管理図 — 異常率"), use_container_width=True)
    with tab3:
        st.plotly_chart(dashboard_summary(sessions), use_container_width=True)

    # ── セッション一覧 ──────────────────────────────────────────────────────────
    with st.expander("📋 セッション一覧", expanded=False):
        disp = sessions[["date", "text_name", "wpm", "stumble_count",
                          "anomaly_rate", "avg_gap_ms", "total_words"]].copy()
        disp["date"] = disp["date"].dt.strftime("%Y-%m-%d")
        disp.columns = ["日付", "テキスト", "WPM", "詰まり数", "異常率", "平均ポーズ(ms)", "単語数"]
        disp["異常率"] = disp["異常率"].map("{:.1%}".format)
        disp["平均ポーズ(ms)"] = disp["平均ポーズ(ms)"].map("{:.0f}".format)
        st.dataframe(disp, use_container_width=True, hide_index=True)


def _demo_data_section():
    st.divider()
    st.subheader("🎮 デモデータで試す")
    demo_child = st.text_input("デモ用子ども名", value="デモたろう")
    n_sess = st.slider("生成するセッション数", 10, 40, 20)
    if st.button("デモデータを生成", type="primary"):
        with st.spinner("デモデータを生成中…"):
            from utils.demo_data import generate_demo_sessions
            ids = generate_demo_sessions(child_name=demo_child, n_sessions=n_sess)
        st.success(f"{len(ids)} セッションを生成しました！ページを再読み込みしてください。")
        st.rerun()


# ════════════════════════════════════════════════════════════════════════════════
# ページ: セッション分析
# ════════════════════════════════════════════════════════════════════════════════

def page_session_analysis():
    st.header("🎙️ 新規セッション分析")

    with st.form("session_form"):
        c1, c2 = st.columns(2)
        child_input = c1.text_input(
            "子どもの名前",
            value=selected_child or "",
            placeholder="例: たろう"
        )
        text_input = c2.text_input("テキスト名", placeholder="例: ももたろう")
        session_date = st.date_input("音読日", value=datetime.now().date())
        notes = st.text_area("メモ (任意)", height=60)

        st.divider()
        mode = st.radio(
            "入力方法",
            ["🎵 音声ファイルをアップロード", "📝 テキストでデモ実行"],
            horizontal=True,
        )

        audio_file = None
        demo_text  = None

        if mode == "🎵 音声ファイルをアップロード":
            audio_file = st.file_uploader(
                "音声ファイル (wav / mp3 / m4a)",
                type=["wav", "mp3", "m4a", "ogg", "flac"],
            )
        else:
            demo_text = st.text_area(
                "テキストを貼り付けてください (単語をスペースで区切る)",
                value="むかし むかし ある ところ に おじいさん と おばあさん が いました",
                height=80,
            )
            demo_wpm = st.slider("シミュレート WPM", 50, 150, 80)
            demo_stumble = st.slider("詰まり確率", 0.0, 0.5, 0.15, 0.01)

        submitted = st.form_submit_button("分析開始 ▶", type="primary")

    if not submitted:
        return

    if not child_input or not text_input:
        st.error("子どもの名前とテキスト名を入力してください。")
        return

    # ── パイプライン実行 ──────────────────────────────────────────────────────
    with st.status("🔄 分析パイプラインを実行中…", expanded=True) as status:

        # 1. 書き起こし
        st.write("📝 Step 1: 音声認識 (Whisper)…")
        if audio_file is not None:
            suffix = Path(audio_file.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(audio_file.read())
                tmp_path = tmp.name
            try:
                from pipeline.transcriber import load_model, transcribe
                model = load_model(whisper_model)
                transcript = transcribe(tmp_path, model=model)
            finally:
                os.unlink(tmp_path)
            audio_filename = audio_file.name
        else:
            transcript = make_demo_transcript(
                demo_text, base_wpm=demo_wpm, stumble_prob=demo_stumble
            )
            audio_filename = None

        st.write(f"   ✅ {transcript.total_words} 単語 / {transcript.duration_s:.1f} 秒")

        # 2. ポーズ検出
        st.write("⏸️ Step 2: ポーズ検出…")
        pauses = detect_pauses(transcript)
        st.write(f"   ✅ {len(pauses)} 件のポーズを検出")

        # 3. Isolation Forest
        st.write("🤖 Step 3: Isolation Forest 異常検知…")
        pauses = detect_anomalies(pauses, transcript, contamination=contamination)
        stumble_count = sum(1 for p in pauses if p.is_anomaly)
        st.write(f"   ✅ {stumble_count} 件の詰まりを検知")

        # 4. 構文解析
        st.write("🔤 Step 4: spaCy 構文解析…")
        try:
            nlp = load_spacy()
            pauses = analyze_stumbles(
                pauses, transcript,
                nlp_spacy=nlp,
                use_stanza=use_stanza,
            )
            st.write("   ✅ 構文解析完了")
        except RuntimeError as e:
            st.warning(f"   ⚠️ {e}\n構文カテゴリなしで続行します。")

        # 5. 指標計算
        st.write("📊 Step 5: 品質指標を計算…")
        metrics = calculate_session_metrics(transcript, pauses)

        # 6. DB 保存
        st.write("💾 Step 6: データベースに保存…")
        session_id = db.save_session(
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
            child_name=child_input,
            text_name=text_input,
            audio_filename=audio_filename,
            date=datetime.combine(session_date, datetime.min.time()),
            notes=notes,
        )
        st.write(f"   ✅ Session ID: {session_id}")

        status.update(label="✅ 分析完了！", state="complete")

    # ── 結果表示 ──────────────────────────────────────────────────────────────
    st.subheader("分析結果")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("WPM",     f"{metrics.wpm:.1f}")
    c2.metric("詰まり数", f"{metrics.stumble_count}")
    c3.metric("異常率",   f"{metrics.anomaly_rate:.1%}")
    c4.metric("平均ポーズ", f"{metrics.avg_gap_ms:.0f} ms")

    # ポーズ分布
    if pauses:
        pauses_df = pd.DataFrame([{
            "gap_duration_ms": p.gap_duration_ms,
            "is_anomaly":      p.is_anomaly,
            "syntax_category": p.syntax_category or "未分類",
        } for p in pauses])
        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(pause_histogram(pauses_df), use_container_width=True)
        with col_b:
            cats = category_counts(pauses, anomaly_only=True)
            if cats:
                st.plotly_chart(pareto_chart(cats), use_container_width=True)
            else:
                st.info("詰まりが検知されませんでした。")

    # 詰まり一覧
    stumbles = [p for p in pauses if p.is_anomaly]
    if stumbles:
        with st.expander(f"🔍 詰まり詳細 ({len(stumbles)} 件)", expanded=True):
            rows = [{
                "時刻 (秒)":      f"{p.gap_start_s:.2f}",
                "ポーズ (ms)":    f"{p.gap_duration_ms:.0f}",
                "直前の単語":     p.word_before or "—",
                "詰まった単語":   p.word_after  or "—",
                "品詞":          p.pos_tag      or "—",
                "カテゴリ":      p.syntax_category or "—",
                "異常スコア":    f"{p.anomaly_score:.3f}" if p.anomaly_score else "—",
            } for p in sorted(stumbles, key=lambda x: x.anomaly_score)]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════════════════
# ページ: 詰まり詳細
# ════════════════════════════════════════════════════════════════════════════════

def page_stumble_detail():
    st.header("🔍 詰まり詳細分析")

    if selected_child is None:
        st.warning("子どもを選択してください。")
        return

    stumbles_df = db.load_stumbles(child_name=selected_child)
    if stumbles_df.empty:
        st.info("詰まりデータがありません。")
        return

    # フィルタ
    anomaly_only = st.checkbox("異常ポーズのみ表示", value=True)
    if anomaly_only:
        stumbles_df = stumbles_df[stumbles_df["is_anomaly"]]

    st.write(f"**{len(stumbles_df)}** 件のポーズ")

    col_a, col_b = st.columns(2)

    # パレート図 (全履歴)
    with col_a:
        cats = stumbles_df["syntax_category"].value_counts().to_dict()
        st.plotly_chart(pareto_chart(cats), use_container_width=True)

    # ポーズ長さ分布
    with col_b:
        st.plotly_chart(pause_histogram(stumbles_df), use_container_width=True)

    # カテゴリ別 ポーズ長さ箱ひげ図
    if "syntax_category" in stumbles_df.columns and not stumbles_df["syntax_category"].isna().all():
        import plotly.express as px
        fig_box = px.box(
            stumbles_df.dropna(subset=["syntax_category"]),
            x="syntax_category", y="gap_duration_ms",
            color="syntax_category",
            title="カテゴリ別 ポーズ長さ分布",
            template=config.PLOTLY_TEMPLATE,
        )
        fig_box.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig_box, use_container_width=True)

    # テーブル
    with st.expander("📋 詰まりデータ一覧", expanded=False):
        disp = stumbles_df[[
            "date", "word_before", "word_after",
            "gap_duration_ms", "syntax_category", "pos_tag", "anomaly_score"
        ]].copy()
        disp["date"] = pd.to_datetime(disp["date"]).dt.strftime("%Y-%m-%d")
        disp.columns = ["日付", "直前", "詰まり語", "ポーズ(ms)", "カテゴリ", "品詞", "スコア"]
        st.dataframe(disp.sort_values("ポーズ(ms)", ascending=False),
                     use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════════════════
# ページ: 成長予測
# ════════════════════════════════════════════════════════════════════════════════

def page_forecast():
    st.header("🔮 読解成長予測 (NeuralProphet)")

    if selected_child is None:
        st.warning("子どもを選択してください。")
        return

    sessions = db.load_sessions(selected_child)
    if sessions.empty:
        st.info("セッションデータがありません。")
        return

    sessions["date"] = pd.to_datetime(sessions["date"])
    n = len(sessions)
    min_n = config.FORECAST_MIN_SESSIONS

    if n < min_n:
        st.warning(
            f"予測には最低 **{min_n} セッション** が必要です。"
            f"現在: **{n} セッション**。\n\n"
            "引き続きデータを蓄積してください。"
        )
        # 現状グラフのみ表示
        st.plotly_chart(dashboard_summary(sessions), use_container_width=True)
        return

    # NeuralProphet 予測
    with st.spinner("NeuralProphet で予測中…"):
        try:
            forecasts = forecast_all(sessions)
        except RuntimeError as e:
            st.error(str(e))
            st.info("予測機能を使わない場合は、下記のグラフで現状を確認できます。")
            st.plotly_chart(dashboard_summary(sessions), use_container_width=True)
            return

    col1, col2 = st.columns(2)

    for col, metric, label in [
        (col1, "wpm",          "WPM (語/分)"),
        (col2, "anomaly_rate", "異常率"),
    ]:
        result = forecasts.get(metric)
        with col:
            if result is None:
                st.info(f"{label}: 予測データ不足")
            else:
                st.plotly_chart(
                    forecast_chart(result.history, result.forecast, metric),
                    use_container_width=True,
                )
                st.caption(f"MAE: {result.mae:.3f} / RMSE: {result.rmse:.3f}")

    # 予測テーブル
    wpm_result = forecasts.get("wpm")
    if wpm_result is not None:
        future = wpm_result.forecast[
            wpm_result.forecast["ds"] > wpm_result.history["ds"].max()
        ].copy()
        if not future.empty:
            with st.expander("📅 予測値テーブル (WPM)", expanded=False):
                tbl = future[["ds"]].copy()
                tbl["予測 WPM"] = future["yhat1"].round(1)
                if "yhat1_lower" in future.columns:
                    tbl["下限 (10%)"] = future["yhat1_lower"].round(1)
                if "yhat1_upper" in future.columns:
                    tbl["上限 (90%)"] = future["yhat1_upper"].round(1)
                tbl["ds"] = tbl["ds"].dt.strftime("%Y-%m-%d")
                tbl = tbl.rename(columns={"ds": "日付"})
                st.dataframe(tbl, use_container_width=True, hide_index=True)

    # アドバイス
    gs = growth_score(sessions)
    if gs:
        st.divider()
        st.subheader("🎯 読解アドバイス")
        stumbles_df = db.load_stumbles(child_name=selected_child)
        if not stumbles_df.empty:
            top_cats = stumbles_df[stumbles_df["is_anomaly"]]["syntax_category"].value_counts().head(3)
            advice_map = {
                "難読漢字":  "漢字の読み練習 — 漢字カードや書き取りで読み方を定着させましょう。",
                "名詞":     "語彙強化 — 物語の登場人物・場所の名前をあらかじめ予習しましょう。",
                "動詞":     "動詞の活用練習 — 「ます形」「て形」などの変化を音読で確認しましょう。",
                "助詞":     "助詞への注意 — 文の区切りを意識して読む練習をしましょう。",
                "接続詞":   "接続表現の理解 — 「しかし」「なぜなら」などの意味を確認しましょう。",
                "固有名詞": "固有名詞の予習 — 人名・地名を事前に読み方を確認しておきましょう。",
                "数詞":     "数字読みの練習 — 大きな数字や分数の読み方に慣れましょう。",
                "その他":   "全体的な読み上げ速度を少しずつ上げる練習をしましょう。",
            }
            for cat, cnt in top_cats.items():
                advice = advice_map.get(cat, "継続して読み練習を行いましょう。")
                st.markdown(f"**{cat}** ({cnt} 件の詰まり): {advice}")
        else:
            st.info("詰まりデータがないためアドバイスを生成できません。")


# ════════════════════════════════════════════════════════════════════════════════
# ルーティング
# ════════════════════════════════════════════════════════════════════════════════

if page == "📊 ダッシュボード":
    page_dashboard()
elif page == "🎙️ セッション分析":
    page_session_analysis()
elif page == "🔍 詰まり詳細":
    page_stumble_detail()
elif page == "🔮 成長予測":
    page_forecast()
