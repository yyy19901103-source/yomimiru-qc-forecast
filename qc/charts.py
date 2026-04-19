"""
qc/charts.py
品質管理チャートの Plotly 実装

- Shewhart 管理図 (X̄ chart)
- パレート図 (詰まりカテゴリ)
- ポーズ分布ヒストグラム
- WPM 時系列 + 予測
- 異常率 時系列 + 予測
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import config
from qc.metrics import ControlLimits, compute_control_limits

C = config.CHART_COLORS
TEMPLATE = config.PLOTLY_TEMPLATE


# ── ヘルパー ──────────────────────────────────────────────────────────────────

def _add_control_bands(fig, limits: ControlLimits, x_range=None,
                        row: int = None, col: int = None):
    """管理限界・警告限界・中心線を fig に追加する (add_hline 使用)"""
    def _hl(y, color, dash, label, row, col):
        kwargs = dict(y=y, line_dash=dash, line_color=color,
                      annotation_text=label,
                      annotation_position="top right",
                      annotation_font_size=10)
        if row is not None and col is not None:
            kwargs.update(row=row, col=col)
        fig.add_hline(**kwargs)

    _hl(limits.ucl,  C["ucl"],    "dash",  f"UCL {limits.ucl:.1f}", row, col)
    _hl(limits.uwl,  C["warning"],"dot",   f"UWL {limits.uwl:.1f}", row, col)
    _hl(limits.mean, C["mean"],   "solid", f"CL {limits.mean:.1f}",  row, col)
    _hl(limits.lwl,  C["warning"],"dot",   f"LWL {limits.lwl:.1f}", row, col)
    if limits.lcl > 0:
        _hl(limits.lcl, C["ucl"], "dash", f"LCL {limits.lcl:.1f}", row, col)


# ── 1. Shewhart 管理図 ────────────────────────────────────────────────────────

def control_chart(
    sessions: pd.DataFrame,
    metric: str = "wpm",
    title: Optional[str] = None,
) -> go.Figure:
    """
    Shewhart X̄ 管理図を作成する。

    UCL/LCL を超えた点は赤マーカーで強調。
    """
    if sessions.empty or metric not in sessions.columns:
        return _empty_fig("データがありません")

    df = sessions.sort_values("date").copy()
    limits = compute_control_limits(df[metric])

    x_vals = df["date"].tolist()
    y_vals = df[metric].tolist()

    # 管理外の点を特定
    if limits:
        ooc_mask = (df[metric] > limits.ucl) | (df[metric] < limits.lcl)
        warn_mask = (~ooc_mask) & (
            (df[metric] > limits.uwl) | (df[metric] < limits.lwl)
        )
    else:
        ooc_mask  = pd.Series([False] * len(df))
        warn_mask = pd.Series([False] * len(df))

    fig = go.Figure()

    # 通常点
    normal = ~ooc_mask & ~warn_mask
    fig.add_trace(go.Scatter(
        x=df.loc[normal, "date"],
        y=df.loc[normal, metric],
        mode="lines+markers",
        name="正常",
        line=dict(color=C["normal"], width=2),
        marker=dict(size=8, color=C["normal"]),
        hovertemplate="%{x|%Y-%m-%d}<br>" + metric + ": %{y:.2f}<extra></extra>",
    ))

    # 警告点
    if warn_mask.any():
        fig.add_trace(go.Scatter(
            x=df.loc[warn_mask, "date"], y=df.loc[warn_mask, metric],
            mode="markers", name="警告",
            marker=dict(size=10, color=C["warning"], symbol="diamond"),
        ))

    # 管理外点
    if ooc_mask.any():
        fig.add_trace(go.Scatter(
            x=df.loc[ooc_mask, "date"], y=df.loc[ooc_mask, metric],
            mode="markers", name="管理外",
            marker=dict(size=12, color=C["anomaly"], symbol="x"),
        ))

    # 管理限界線
    if limits:
        _add_control_bands(fig, limits)

    label_map = {"wpm": "WPM (語/分)", "anomaly_rate": "異常率",
                 "avg_gap_ms": "平均ポーズ (ms)"}
    fig.update_layout(
        title=title or f"Shewhart 管理図 — {label_map.get(metric, metric)}",
        xaxis_title="日付",
        yaxis_title=label_map.get(metric, metric),
        template=TEMPLATE,
        height=420,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


# ── 2. パレート図 ─────────────────────────────────────────────────────────────

def pareto_chart(category_counts: dict[str, int]) -> go.Figure:
    """
    詰まりカテゴリのパレート図 (棒グラフ + 累積折れ線)
    """
    if not category_counts:
        return _empty_fig("詰まりカテゴリデータがありません")

    cats  = list(category_counts.keys())
    cnts  = list(category_counts.values())
    total = sum(cnts)
    cumul = [sum(cnts[:i+1]) / total * 100 for i in range(len(cnts))]

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(go.Bar(
        x=cats, y=cnts,
        name="件数",
        marker_color=C["normal"],
        hovertemplate="%{x}: %{y} 件<extra></extra>",
    ), secondary_y=False)

    fig.add_trace(go.Scatter(
        x=cats, y=cumul,
        name="累積 (%)",
        mode="lines+markers",
        line=dict(color=C["anomaly"], width=2),
        marker=dict(size=8),
        hovertemplate="%{x}: %{y:.1f}%<extra></extra>",
    ), secondary_y=True)

    # 80% 線
    fig.add_hline(y=80, line_dash="dash", line_color=C["warning"],
                  secondary_y=True, annotation_text="80%")

    fig.update_layout(
        title="パレート図 — 詰まりカテゴリ別分布",
        template=TEMPLATE, height=420,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    fig.update_yaxes(title_text="件数", secondary_y=False)
    fig.update_yaxes(title_text="累積割合 (%)", secondary_y=True, range=[0, 105])
    return fig


# ── 3. ポーズ分布ヒストグラム ─────────────────────────────────────────────────

def pause_histogram(pauses_df: pd.DataFrame) -> go.Figure:
    """ポーズ長さの分布を異常 / 正常で色分けして表示"""
    if pauses_df.empty:
        return _empty_fig("ポーズデータがありません")

    fig = go.Figure()

    normal  = pauses_df[~pauses_df["is_anomaly"]]
    anomaly = pauses_df[pauses_df["is_anomaly"]]

    if not normal.empty:
        fig.add_trace(go.Histogram(
            x=normal["gap_duration_ms"],
            name="通常ポーズ",
            marker_color=C["normal"], opacity=0.7,
            xbins=dict(size=100),
        ))

    if not anomaly.empty:
        fig.add_trace(go.Histogram(
            x=anomaly["gap_duration_ms"],
            name="詰まり (異常)",
            marker_color=C["anomaly"], opacity=0.8,
            xbins=dict(size=100),
        ))

    fig.update_layout(
        barmode="overlay",
        title="ポーズ長さ分布",
        xaxis_title="ポーズ長さ (ms)",
        yaxis_title="件数",
        template=TEMPLATE, height=380,
    )
    return fig


# ── 4. 予測チャート ───────────────────────────────────────────────────────────

def forecast_chart(history: pd.DataFrame, forecast: pd.DataFrame,
                   metric: str = "wpm") -> go.Figure:
    """
    NeuralProphet の予測結果を可視化する。
    - 実績: 実線
    - 予測: 破線 + 信頼区間の塗りつぶし
    """
    label_map = {"wpm": "WPM (語/分)", "anomaly_rate": "異常率 (0–1)"}
    label = label_map.get(metric, metric)

    fig = go.Figure()

    # 実績
    fig.add_trace(go.Scatter(
        x=history["ds"], y=history["y"],
        mode="lines+markers",
        name="実績",
        line=dict(color=C["normal"], width=2),
        marker=dict(size=7),
    ))

    # 予測 (将来のみ)
    future = forecast[forecast["ds"] > history["ds"].max()]
    if not future.empty:
        lo_col = "yhat1_lower" if "yhat1_lower" in future.columns else None
        hi_col = "yhat1_upper" if "yhat1_upper" in future.columns else None

        if lo_col and hi_col:
            # 信頼区間
            fig.add_trace(go.Scatter(
                x=pd.concat([future["ds"], future["ds"].iloc[::-1]]),
                y=pd.concat([future[hi_col], future[lo_col].iloc[::-1]]),
                fill="toself",
                fillcolor="rgba(155,89,182,0.15)",
                line=dict(color="rgba(255,255,255,0)"),
                name="予測区間 (90%)",
                showlegend=True,
            ))

        fig.add_trace(go.Scatter(
            x=future["ds"], y=future["yhat1"],
            mode="lines+markers",
            name="予測",
            line=dict(color=C["forecast"], width=2, dash="dash"),
            marker=dict(size=7, symbol="diamond"),
        ))

    fig.update_layout(
        title=f"NeuralProphet 予測 — {label}",
        xaxis_title="日付",
        yaxis_title=label,
        template=TEMPLATE, height=420,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


# ── 5. 複合ダッシュボード ─────────────────────────────────────────────────────

def dashboard_summary(sessions: pd.DataFrame) -> go.Figure:
    """WPM / 異常率 / 平均ポーズを 3 段で並べた概要チャート"""
    metrics = [
        ("wpm",          "WPM (語/分)"),
        ("anomaly_rate", "異常率"),
        ("avg_gap_ms",   "平均ポーズ (ms)"),
    ]
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        subplot_titles=[m[1] for m in metrics],
        vertical_spacing=0.08,
    )

    df = sessions.sort_values("date")
    for row_idx, (col, lbl) in enumerate(metrics, start=1):
        if col not in df.columns:
            continue
        fig.add_trace(go.Scatter(
            x=df["date"], y=df[col],
            mode="lines+markers",
            name=lbl,
            line=dict(width=2),
        ), row=row_idx, col=1)

        limits = compute_control_limits(df[col])
        if limits:
            for y_val, color, dash in [
                (limits.ucl, C["ucl"],    "dash"),
                (limits.mean, C["mean"],  "dot"),
                (limits.lcl, C["ucl"],    "dash"),
            ]:
                fig.add_hline(y=y_val, line_dash=dash, line_color=color,
                              row=row_idx, col=1)

    fig.update_layout(
        title="読解品質 サマリダッシュボード",
        template=TEMPLATE, height=720, showlegend=False,
    )
    return fig


# ── ユーティリティ ────────────────────────────────────────────────────────────

def _empty_fig(message: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, xref="paper", yref="paper",
                       x=0.5, y=0.5, showarrow=False, font=dict(size=16))
    fig.update_layout(template=TEMPLATE, height=300)
    return fig
