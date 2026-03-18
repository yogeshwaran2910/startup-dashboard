"""
charts.py
=========
All Plotly chart builders for the Startup Dashboard.
Every function returns a go.Figure that Streamlit renders via st.plotly_chart().
"""
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from preprocessing import IND_COLORS, CTY_COLORS, STAGES, ERAS

# ─────────────────────────────────────────────────────────────────────────────
# THEME DEFAULTS
# ─────────────────────────────────────────────────────────────────────────────
_PLOT_BG  = "#1E293B"
_PAPER_BG = "#1E293B"
_FONT     = dict(color="#E2E8F0", family="Inter, sans-serif")
_GRID     = "#334155"
_TICK     = dict(color="#94A3B8")
_GOLD     = "#F59E0B"
_BLUE     = "#3B82F6"
_GREEN    = "#10B981"
_RED      = "#EF4444"


def _base(title: str = "", height: int = 400) -> dict:
    return dict(
        plot_bgcolor =_PLOT_BG,
        paper_bgcolor=_PAPER_BG,
        font=_FONT,
        height=height,
        title=dict(text=title, font=dict(size=14, color="#F1F5F9"), x=0.01),
        margin=dict(l=12, r=12, t=46, b=12),
        xaxis=dict(gridcolor=_GRID, zerolinecolor=_GRID, tickfont=dict(size=10, **_TICK)),
        yaxis=dict(gridcolor=_GRID, zerolinecolor=_GRID, tickfont=dict(size=10, **_TICK)),
    )


def _clean(fig: go.Figure, title="", height=400) -> go.Figure:
    fig.update_layout(**_base(title, height))
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# OVERVIEW CHARTS
# ─────────────────────────────────────────────────────────────────────────────
def industry_success_bar(df: pd.DataFrame) -> go.Figure:
    d = df.groupby("Industry")["Success Score"].mean().sort_values(ascending=True)
    colors = [IND_COLORS.get(i, "#888") for i in d.index]
    fig = go.Figure(go.Bar(
        x=d.values, y=d.index,
        orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{v:.2f}" for v in d.values],
        textposition="outside",
        textfont=dict(size=10, color="#F1F5F9"),
        hovertemplate="<b>%{y}</b><br>Avg Success Score: %{x:.2f}<extra></extra>",
    ))
    fig.add_vline(x=d.mean(), line_dash="dash", line_color=_GOLD,
                  annotation_text=f" Avg {d.mean():.2f}",
                  annotation_font_color=_GOLD)
    _clean(fig, "Avg Success Score by Industry", 400)
    fig.update_xaxes(range=[4.4, 5.5])
    return fig


def funding_efficiency_bar(df: pd.DataFrame) -> go.Figure:
    d = df.groupby("Industry")["Funding_Efficiency"].mean().sort_values(ascending=True)
    colors = [_GREEN if v >= 7 else _GOLD if v >= 6 else _RED for v in d.values]
    fig = go.Figure(go.Bar(
        x=d.values, y=d.index,
        orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{v:.2f}×" for v in d.values],
        textposition="outside",
        textfont=dict(size=10, color="#F1F5F9"),
        hovertemplate="<b>%{y}</b><br>Efficiency: %{x:.2f}×<extra></extra>",
    ))
    fig.add_vline(x=d.mean(), line_dash="dash", line_color="#94A3B8",
                  annotation_text=f" Avg {d.mean():.2f}×",
                  annotation_font_color="#94A3B8")
    _clean(fig, "Funding Efficiency — Revenue per $1M Invested", 400)
    fig.update_xaxes(range=[0, 11])
    return fig


def country_high_success_bar(df: pd.DataFrame) -> go.Figure:
    d = (df.groupby("Country")["High_Success"].mean() * 100
         ).sort_values(ascending=True)
    colors = [CTY_COLORS.get(c, "#888") for c in d.index]
    fig = go.Figure(go.Bar(
        x=d.values, y=d.index,
        orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{v:.1f}%" for v in d.values],
        textposition="outside",
        textfont=dict(size=10, color="#F1F5F9"),
        hovertemplate="<b>%{y}</b><br>High-Success Rate: %{x:.1f}%<extra></extra>",
    ))
    fig.add_vline(x=33.0, line_dash="dash", line_color=_GOLD,
                  annotation_text=" Global avg 33%",
                  annotation_font_color=_GOLD)
    _clean(fig, "High-Success Rate by Country (%)", 400)
    fig.update_xaxes(range=[25, 42])
    return fig


def exit_donut(df: pd.DataFrame) -> go.Figure:
    d = df["Exit_Status"].value_counts().reset_index()
    d.columns = ["Exit_Status", "Count"]
    fig = go.Figure(go.Pie(
        labels=d["Exit_Status"],
        values=d["Count"],
        hole=0.55,
        marker=dict(
            colors=[_BLUE, _GOLD, _GREEN, _RED],
            line=dict(color="#0F172A", width=2),
        ),
        textinfo="label+percent",
        textfont=dict(size=11, color="#F1F5F9"),
        hovertemplate="<b>%{label}</b><br>Count: %{value:,}<extra></extra>",
    ))
    fig.add_annotation(text="<b>EXIT<br>STRATEGY</b>",
                       x=0.5, y=0.5, showarrow=False,
                       font=dict(size=12, color="#F1F5F9"))
    _clean(fig, "Exit Strategy Distribution", 400)
    fig.update_layout(
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.18,
                    font=dict(color="#94A3B8", size=10)),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# INDUSTRY CHARTS
# ─────────────────────────────────────────────────────────────────────────────
def stage_success_valuation(df: pd.DataFrame) -> go.Figure:
    d = (df.groupby("Funding Stage")
         .agg(AvgS=("Success Score","mean"), AvgV=("Valuation ($B)","mean"))
         .reindex(STAGES).reset_index())
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=("Avg Success Score", "Avg Valuation ($B)"),
                        horizontal_spacing=0.12)
    fig.add_trace(go.Bar(
        x=d["Funding Stage"], y=d["AvgS"],
        marker=dict(color=[_GREEN if v == d["AvgS"].max() else _BLUE
                            for v in d["AvgS"]], line=dict(width=0)),
        text=d["AvgS"].round(2), textposition="outside",
        textfont=dict(color="#F1F5F9", size=10),
        hovertemplate="<b>%{x}</b><br>Avg Success: %{y:.2f}<extra></extra>",
    ), row=1, col=1)
    fig.add_trace(go.Bar(
        x=d["Funding Stage"], y=d["AvgV"],
        marker=dict(color=[_GOLD if v == d["AvgV"].max() else "#6366F1"
                            for v in d["AvgV"]], line=dict(width=0)),
        text=d["AvgV"].round(1), textposition="outside",
        textfont=dict(color="#F1F5F9", size=10),
        hovertemplate="<b>%{x}</b><br>Avg Valuation: $%{y:.1f}B<extra></extra>",
    ), row=1, col=2)
    fig.update_layout(**_base("Funding Stage: Success Score vs Valuation", 380))
    fig.update_layout(showlegend=False)
    for ann in fig.layout.annotations:
        ann.font = dict(color="#94A3B8", size=11)
    fig.update_xaxes(tickfont=dict(color="#94A3B8", size=10), gridcolor=_GRID)
    fig.update_yaxes(tickfont=dict(color="#94A3B8", size=9),  gridcolor=_GRID)
    return fig


def era_industry_grouped(df: pd.DataFrame, top_n: int = 5) -> go.Figure:
    from preprocessing import INDUSTRIES
    top_inds = df.groupby("Industry")["Success Score"].mean()\
                 .sort_values(ascending=False).head(top_n).index.tolist()
    ep = (df.groupby(["Era", "Industry"])["High_Success"]
            .mean().reset_index())
    ep["HR_pct"] = (ep["High_Success"] * 100).round(1)
    fig = go.Figure()
    for ind in top_inds:
        sub = ep[ep["Industry"] == ind]
        fig.add_trace(go.Bar(
            name=ind,
            x=sub["Era"].astype(str),
            y=sub["HR_pct"],
            marker=dict(color=IND_COLORS.get(ind, "#888"), line=dict(width=0)),
            hovertemplate=f"<b>{ind}</b><br>Era: %{{x}}<br>High Success: %{{y:.1f}}%<extra></extra>",
        ))
    _clean(fig, f"High-Success Rate by Era × Industry (Top {top_n} Industries)", 380)
    fig.update_layout(
        barmode="group",
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    font=dict(color="#94A3B8", size=10),
                    bgcolor="rgba(0,0,0,0)"),
    )
    return fig


def tech_stack_bar(df: pd.DataFrame) -> go.Figure:
    d = (df.groupby("Tech Stack")["High_Success"]
           .mean().reset_index())
    d["HR_pct"] = (d["High_Success"] * 100).round(1)
    d = d.sort_values("HR_pct", ascending=False)
    fig = go.Figure(go.Bar(
        x=d["Tech Stack"], y=d["HR_pct"],
        marker=dict(
            color=[_BLUE, "#8B5CF6", _GREEN, _GOLD, _RED],
            line=dict(width=0),
        ),
        text=d["HR_pct"].apply(lambda v: f"{v:.1f}%"),
        textposition="outside",
        textfont=dict(color="#F1F5F9", size=11),
        hovertemplate="<b>%{x}</b><br>High-Success Rate: %{y:.1f}%<extra></extra>",
    ))
    fig.add_hline(y=33.0, line_dash="dash", line_color=_GOLD,
                  annotation_text=" avg 33%",
                  annotation_font_color=_GOLD)
    _clean(fig, "High-Success Rate by Tech Stack (%)", 340)
    fig.update_yaxes(range=[28, 40], gridcolor=_GRID)
    return fig


def correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    num_cols = [
        "Total Funding ($M)", "Annual Revenue ($M)", "Valuation ($B)",
        "Number of Employees", "Startup_Age", "Funding_Efficiency",
        "Customer Base (Millions)", "Social Media Followers",
    ]
    labels = ["Funding", "Revenue", "Valuation", "Employees",
              "Age", "Efficiency", "Customers", "SocMedia", "Success"]
    cmat = df[num_cols + ["Success Score"]].corr().round(3)
    fig = go.Figure(go.Heatmap(
        z=cmat.values, x=labels, y=labels,
        colorscale=[[0, _RED], [0.5, "#1E293B"], [1, _GREEN]],
        zmid=0, zmin=-0.5, zmax=0.5,
        text=cmat.values.round(2),
        texttemplate="%{text}",
        textfont=dict(size=9, color="white"),
        hovertemplate="%{y} vs %{x}<br>r = %{z:.3f}<extra></extra>",
        showscale=True,
        colorbar=dict(
            tickfont=dict(color="#94A3B8", size=9),
            bgcolor="#1E293B", bordercolor="#334155",
            title=dict(text="r", font=dict(color="#94A3B8", size=9)),
        ),
    ))
    _clean(fig, "Correlation Matrix — What Actually Predicts Success?", 420)
    fig.update_layout(margin=dict(l=70, r=20, t=50, b=80))
    fig.update_xaxes(tickfont=dict(size=9, color="#94A3B8"), tickangle=-30)
    fig.update_yaxes(tickfont=dict(size=9, color="#94A3B8"))
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# COUNTRY CHARTS
# ─────────────────────────────────────────────────────────────────────────────
def country_heatmap(df: pd.DataFrame) -> go.Figure:
    hm = (df.pivot_table(values="High_Success",
                          index="Country",
                          columns="Industry",
                          aggfunc="mean") * 100).round(1)
    fig = go.Figure(go.Heatmap(
        z=hm.values, x=hm.columns.tolist(), y=hm.index.tolist(),
        colorscale=[[0,"#1E293B"],[0.3,_RED],[0.6,_GOLD],[1,_GREEN]],
        text=hm.values,
        texttemplate="%{text:.1f}%",
        textfont=dict(size=8, color="white"),
        hovertemplate="<b>%{y} × %{x}</b><br>High-Success Rate: %{z:.1f}%<extra></extra>",
        showscale=True,
        colorbar=dict(
            tickfont=dict(color="#94A3B8", size=9),
            bgcolor="#1E293B", bordercolor="#334155",
            title=dict(text="High Succ%", font=dict(color="#94A3B8", size=9)),
        ),
    ))
    _clean(fig, "High-Success Rate Heatmap: Country × Industry (%)", 440)
    fig.update_layout(margin=dict(l=80, r=20, t=50, b=80))
    fig.update_xaxes(tickfont=dict(size=9, color="#94A3B8"), tickangle=-30)
    fig.update_yaxes(tickfont=dict(size=9, color="#94A3B8"))
    return fig


def ecosystem_score_bar(cm: pd.DataFrame) -> go.Figure:
    d = cm.sort_values("EcoScore10", ascending=True)
    colors = [CTY_COLORS.get(c, "#888") for c in d["Country"]]
    fig = go.Figure(go.Bar(
        x=d["EcoScore10"], y=d["Country"],
        orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=d["EcoScore10"].apply(lambda v: f"{v:.2f}"),
        textposition="outside",
        textfont=dict(size=10, color="#F1F5F9"),
        hovertemplate="<b>%{y}</b><br>Ecosystem Score: %{x:.2f}/10<extra></extra>",
    ))
    _clean(fig, "Composite Ecosystem Score per Country (0–10)", 400)
    fig.update_xaxes(range=[0, 11])
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# TOP COMBOS CHARTS
# ─────────────────────────────────────────────────────────────────────────────
def top_combos_bubble(combo: pd.DataFrame) -> go.Figure:
    top = combo.head(10)
    fig = go.Figure()
    for _, row in top.iterrows():
        fig.add_trace(go.Scatter(
            x=[row["AvgFunding"]],
            y=[row["HighRate_pct"]],
            mode="markers+text",
            marker=dict(
                size=row["Count"] * 1.2,
                color=IND_COLORS.get(row["Industry"], "#888"),
                line=dict(color="white", width=1.5),
                opacity=0.85,
            ),
            text=[f"<b>{row['Country']}</b><br>{row['Industry']}"],
            textposition="top center",
            textfont=dict(size=9, color="#F1F5F9"),
            hovertemplate=(
                f"<b>{row['Country']} · {row['Industry']}</b><br>"
                f"High Success: {row['HighRate_pct']}%<br>"
                f"Avg Funding: ${row['AvgFunding']:.0f}M<br>"
                f"Count: {int(row['Count'])}<extra></extra>"
            ),
            showlegend=False,
        ))
    fig.add_hline(y=33.0, line_dash="dash", line_color=_GOLD,
                  annotation_text=" Global avg 33%",
                  annotation_font_color=_GOLD)
    _clean(fig, "Top 10 Country×Industry — Success Rate vs Avg Funding (bubble=count)", 440)
    fig.update_xaxes(title="Avg Funding ($M)", gridcolor=_GRID)
    fig.update_yaxes(title="High-Success Rate (%)", gridcolor=_GRID)
    return fig


def top_combos_bar(combo: pd.DataFrame) -> go.Figure:
    top = combo.head(10).sort_values("HighRate_pct", ascending=True)
    labels = top["Country"] + " · " + top["Industry"]
    colors = [IND_COLORS.get(i, "#888") for i in top["Industry"]]
    fig = go.Figure(go.Bar(
        x=top["HighRate_pct"], y=labels,
        orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{v:.1f}%" for v in top["HighRate_pct"]],
        textposition="outside",
        textfont=dict(size=10, color="#F1F5F9"),
        hovertemplate="<b>%{y}</b><br>High-Success Rate: %{x:.1f}%<extra></extra>",
    ))
    fig.add_vline(x=33.0, line_dash="dash", line_color=_GOLD,
                  annotation_text=" avg 33%",
                  annotation_font_color=_GOLD)
    _clean(fig, "Top 10 Country-Industry Combinations by High-Success Rate (%)", 420)
    fig.update_xaxes(range=[28, 55])
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# TREND CHARTS
# ─────────────────────────────────────────────────────────────────────────────
def year_trend_dual(df: pd.DataFrame) -> go.Figure:
    yt = df.groupby("Founded Year").agg(
        Count=("Startup Name","count"),
        AvgS =("Success Score", "mean"),
    ).reset_index()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(
        x=yt["Founded Year"], y=yt["AvgS"],
        name="Avg Success Score",
        mode="lines+markers",
        line=dict(color=_BLUE, width=2.5),
        marker=dict(size=5),
        fill="tozeroy",
        fillcolor="rgba(59,130,246,0.08)",
        hovertemplate="Year: %{x}<br>Avg Success: %{y:.2f}<extra></extra>",
    ), secondary_y=False)
    fig.add_trace(go.Bar(
        x=yt["Founded Year"], y=yt["Count"],
        name="Startup Count",
        opacity=0.25,
        marker=dict(color=_GOLD),
        hovertemplate="Year: %{x}<br>Count: %{y}<extra></extra>",
    ), secondary_y=True)
    fig.add_hline(y=yt["AvgS"].mean(), line_dash="dot",
                  line_color="#94A3B8", secondary_y=False)
    fig.update_layout(
        **_base("Avg Success Score Trend by Founding Year (2000–2022)", 400),
        showlegend=True,
        legend=dict(orientation="h", yanchor="top", y=1.12,
                    font=dict(color="#94A3B8", size=10),
                    bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_yaxes(title_text="Avg Success Score", secondary_y=False,
                     gridcolor=_GRID, tickfont=dict(color="#94A3B8"), range=[4.2, 5.9])
    fig.update_yaxes(title_text="Startup Count", secondary_y=True,
                     gridcolor="rgba(0,0,0,0)", tickfont=dict(color=_GOLD))
    fig.update_xaxes(tickfont=dict(color="#94A3B8", size=9))
    return fig


def exit_success_grouped(df: pd.DataFrame) -> go.Figure:
    d = df.groupby("Exit_Status").agg(
        AvgSuccess=("Success Score","mean"),
        Count     =("Startup Name","count"),
    ).reset_index().sort_values("AvgSuccess", ascending=False)
    fig = go.Figure(go.Bar(
        x=d["Exit_Status"], y=d["AvgSuccess"],
        marker=dict(
            color=[_GOLD if v == d["AvgSuccess"].max() else _BLUE
                   for v in d["AvgSuccess"]],
            line=dict(width=0),
        ),
        text=d["AvgSuccess"].round(2),
        textposition="outside",
        textfont=dict(color="#F1F5F9", size=11),
        hovertemplate="<b>%{x}</b><br>Avg Success: %{y:.2f}<extra></extra>",
    ))
    _clean(fig, "Avg Success Score by Exit Strategy", 360)
    fig.update_yaxes(range=[4.85, 5.1], gridcolor=_GRID)
    return fig


def funding_stage_high_success(df: pd.DataFrame) -> go.Figure:
    d = (df.groupby("Funding Stage")["High_Success"]
           .mean().reindex(STAGES).reset_index())
    d["HR_pct"] = (d["High_Success"] * 100).round(1)
    fig = go.Figure(go.Bar(
        x=d["Funding Stage"], y=d["HR_pct"],
        marker=dict(
            color=[_GREEN if v == d["HR_pct"].max() else _BLUE
                   for v in d["HR_pct"]],
            line=dict(width=0),
        ),
        text=d["HR_pct"].apply(lambda v: f"{v:.1f}%"),
        textposition="outside",
        textfont=dict(color="#F1F5F9", size=11),
        hovertemplate="<b>%{x}</b><br>High-Success Rate: %{y:.1f}%<extra></extra>",
    ))
    fig.add_hline(y=33.0, line_dash="dash", line_color=_GOLD,
                  annotation_text=" avg 33%",
                  annotation_font_color=_GOLD)
    _clean(fig, "High-Success Rate by Funding Stage (%)", 340)
    fig.update_yaxes(range=[28, 40], gridcolor=_GRID)
    return fig


def success_score_distribution(df: pd.DataFrame) -> go.Figure:
    d = df["Success Score"].value_counts().sort_index()
    fig = go.Figure(go.Bar(
        x=d.index, y=d.values,
        marker=dict(
            color=[_GREEN if x >= 7 else _GOLD if x >= 4 else _RED
                   for x in d.index],
            line=dict(width=0),
        ),
        text=d.values,
        textposition="outside",
        textfont=dict(color="#F1F5F9", size=11),
        hovertemplate="Score %{x}: %{y:,} startups<extra></extra>",
    ))
    _clean(fig, "Success Score Distribution (1–9)", 340)
    fig.update_xaxes(tickmode="linear", dtick=1)
    return fig
