"""
app.py
======
UpGrad Data & AI Hackathon 2025
Global Startup Success Analysis — Streamlit Dashboard

Run:
    streamlit run app.py

Structure:
    Page 1  Overview        — KPIs + story + 4 charts
    Page 2  Industry        — Funding-Stage slicer + 4 charts + comparison table
    Page 3  Country         — Era slicer + 2 charts + ecosystem table
    Page 4  Top Combos      — Full 100-combo ranking + bubble + bar charts
    Page 5  Trends          — Year trend + exit analysis + stage breakdown
    Page 6  Preprocessing   — Full pipeline log + data preview + corr heatmap
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

import preprocessing as pp
import charts as ch

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Startup Funding analysis Analysis | UpGrad Hackathon 2026",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Dark theme override */
:root {
    --bg: #0F172A;
    --card: #1E293B;
    --border: #334155;
    --text: #F1F5F9;
    --muted: #94A3B8;
    --blue: #3B82F6;
    --green: #10B981;
    --gold: #F59E0B;
    --red: #EF4444;
    --purple: #8B5CF6;
}
.stApp { background-color: var(--bg) !important; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #0D1B2A !important;
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] * { color: var(--text) !important; }

/* KPI metric cards */
.kpi-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 18px 20px;
    text-align: center;
}
.kpi-value { font-size: 28px; font-weight: 700; line-height: 1; }
.kpi-label { font-size: 11px; color: var(--muted); text-transform: uppercase;
             letter-spacing: .06em; margin-top: 4px; }
.kpi-sub   { font-size: 11px; color: var(--muted); margin-top: 3px; }

/* Story box */
.story-box {
    background: var(--card);
    border: 1px solid var(--border);
    border-left: 4px solid var(--blue);
    border-radius: 0 8px 8px 0;
    padding: 16px 18px;
    margin-bottom: 14px;
    font-size: 13px;
    line-height: 1.75;
    color: #CBD5E1;
}
.story-box strong { color: var(--text); }
.story-box .callout {
    background: rgba(59,130,246,.1);
    border-left: 3px solid var(--blue);
    padding: 8px 12px;
    border-radius: 0 6px 6px 0;
    margin: 10px 0;
    color: var(--text);
    font-size: 12.5px;
}

/* Insight badge strip */
.badge-strip {
    display: flex; gap: 12px; margin-bottom: 16px; flex-wrap: wrap;
}
.badge {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 16px;
    text-align: center;
    min-width: 130px;
}
.badge-num { font-size: 26px; font-weight: 700; }
.badge-lbl { font-size: 10px; color: var(--muted); margin-top: 3px; line-height: 1.4; }

/* Section header */
.sec-header {
    font-size: 16px; font-weight: 700; color: var(--text);
    border-bottom: 2px solid var(--blue);
    padding-bottom: 6px; margin: 14px 0 10px 0;
}

/* Preproc step */
.step-row {
    display: flex; gap: 12px; padding: 10px 0;
    border-bottom: 1px solid var(--border);
}
.step-num {
    width: 28px; height: 28px; border-radius: 50%;
    background: var(--blue); color: #fff;
    font-size: 12px; font-weight: 700;
    display: flex; align-items: center; justify-content: center;
    flex-shrink: 0;
}
.step-body h4 { font-size: 13px; font-weight: 600; color: var(--text); }
.step-body p  { font-size: 12px; color: var(--muted); margin: 3px 0 0; }
.step-res     { color: var(--green); font-size: 11.5px; margin-top: 3px; }

/* Table */
.styled-table {
    width: 100%; border-collapse: collapse; font-size: 12px;
}
.styled-table th {
    background: #1E3A5F; padding: 9px 12px; text-align: left;
    font-weight: 600; color: var(--muted);
    border-bottom: 2px solid var(--border);
}
.styled-table td {
    padding: 8px 12px; border-bottom: 1px solid var(--border);
    color: var(--text);
}
.styled-table tr:hover td { background: rgba(59,130,246,.05); }
.tag-g { background:rgba(16,185,129,.15); color:#10B981;
          padding:2px 7px; border-radius:4px; font-size:10px; font-weight:600; }
.tag-r { background:rgba(239,68,68,.15);  color:#EF4444;
          padding:2px 7px; border-radius:4px; font-size:10px; font-weight:600; }
.tag-b { background:rgba(59,130,246,.15); color:#3B82F6;
          padding:2px 7px; border-radius:4px; font-size:10px; font-weight:600; }
.tag-gd{ background:rgba(245,158,11,.15); color:#F59E0B;
          padding:2px 7px; border-radius:4px; font-size:10px; font-weight:600; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING (cached)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df, cm, corr, log = pp.run_pipeline("data.csv")
    ind_stats  = pp.get_industry_stats(df)
    cty_stats  = pp.get_country_stats(df)
    top_combos = pp.get_top_combos(df)
    year_trend = pp.get_year_trend(df)
    stage_stats= pp.get_stage_stats(df)
    exit_stats = pp.get_exit_stats(df)
    return df, cm, corr, log, ind_stats, cty_stats, top_combos, year_trend, stage_stats, exit_stats

(df, cm, corr, pipe_log,
 ind_stats, cty_stats, top_combos,
 year_trend, stage_stats, exit_stats) = load_data()


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🚀 Startup Funding \nUpGrad Data sciece Hackathon 2026")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["📊 Overview",
         "🏭 Industry Analysis",
         "🌍 Country Analysis",
         "🏆 Top Combinations",
         "📈 Trends & Exit",
         "🔬 Preprocessing"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("**Dataset**")
    st.markdown(f"- `{len(df):,}` startups")
    st.markdown(f"- `{df['Country'].nunique()}` countries")
    st.markdown(f"- `{df['Industry'].nunique()}` industries")
    st.markdown(f"- `{df.shape[1]}` variables (22)")
    st.markdown(f"- `2000–2022` founding years")
    st.markdown("---")
    st.markdown("**Key Finding**")
    st.markdown(
        "> 🎯 **India · EdTech = 47.7%** high-success rate — #1 of all 100 "
        "country-industry combinations. **1.45×** the global average of 33%."
    )
    st.markdown("---")
    st.caption("Built By Null coders 👨‍💻")


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def kpi(label, value, color="#3B82F6", sub=""):
    st.markdown(
        f"""<div class="kpi-card" style="border-top:3px solid {color}">
              <div class="kpi-value" style="color:{color}">{value}</div>
              <div class="kpi-label">{label}</div>
              <div class="kpi-sub">{sub}</div>
            </div>""",
        unsafe_allow_html=True,
    )


def section_header(text: str):
    st.markdown(f'<div class="sec-header">{text}</div>', unsafe_allow_html=True)


def chart(fig, key="", use_container_width=True):
    st.plotly_chart(fig, use_container_width=use_container_width,
                    config={"displayModeBar": True, "displaylogo": False}, key=key)


def get_filtered_df(df, country="All", industry="All",
                    stage="All", era="All"):
    return pp.filter_df(df, country, industry, stage, era)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 1 — OVERVIEW
# ─────────────────────────────────────────────────────────────────────────────
if page == "📊 Overview":
    st.title("Global Startup Success Analysis")
    st.caption("5,000 startups · 10 countries · 10 industries · 2000–2022 · UpGrad Hackathon 2025")

    # ── Slicers ────────────────────────────────────────────────────────────
    section_header("🎛️ Interactive Filters — Select to update all KPIs")
    col_c, col_i = st.columns(2)
    with col_c:
        sel_country = st.selectbox(
            "Country Filter",
            ["All"] + pp.COUNTRIES,
            key="ov_country",
        )
    with col_i:
        sel_industry = st.selectbox(
            "Industry Filter",
            ["All"] + pp.INDUSTRIES,
            key="ov_industry",
        )

    fdf = get_filtered_df(df, sel_country, sel_industry)

    if len(fdf) == 0:
        st.warning("No data for this combination.")
        st.stop()

    avg_s  = round(fdf["Success Score"].mean(), 2)
    hi_r   = round(fdf["High_Success"].mean() * 100, 1)
    ipo_r  = round((fdf["IPO?"] == "Yes").mean() * 100, 1)
    eff_r  = round(fdf["Funding_Efficiency"].mean(), 2)
    fund_r = round(fdf["Total Funding ($M)"].mean(), 1)

    # ── KPI Cards ──────────────────────────────────────────────────────────
    section_header("📌 Key Performance Indicators")
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1: kpi("Startups Analysed", f"{len(fdf):,}", "#3B82F6", "in current filter")
    with k2: kpi("Avg Success Score",  f"{avg_s}",     "#10B981", "out of 9.0")
    with k3: kpi("High-Success Rate",  f"{hi_r}%",     "#F59E0B", "scored 7 or above")
    with k4: kpi("IPO Rate",           f"{ipo_r}%",    "#8B5CF6", "went public")
    with k5: kpi("Fund Efficiency",    f"{eff_r}×",    "#EF4444", "revenue per $1M raised")

    st.markdown("&nbsp;", unsafe_allow_html=True)

    # ── Insight Badges ─────────────────────────────────────────────────────
    section_header("⭐ 5 Headline Insights")
    b1, b2, b3, b4, b5 = st.columns(5)
    with b1:
        st.markdown("""<div class="badge">
            <div class="badge-num" style="color:#F59E0B">47.7%</div>
            <div class="badge-lbl">India·EdTech<br>High-Success Rate</div>
        </div>""", unsafe_allow_html=True)
    with b2:
        st.markdown("""<div class="badge">
            <div class="badge-num" style="color:#10B981">8.36×</div>
            <div class="badge-lbl">Gaming Funding<br>Efficiency</div>
        </div>""", unsafe_allow_html=True)
    with b3:
        st.markdown("""<div class="badge">
            <div class="badge-num" style="color:#3B82F6">71%</div>
            <div class="badge-lbl">Efficiency gap<br>Gaming vs Logistics</div>
        </div>""", unsafe_allow_html=True)
    with b4:
        st.markdown("""<div class="badge">
            <div class="badge-num" style="color:#8B5CF6">35.6%</div>
            <div class="badge-lbl">Australia<br>High-Success Rate</div>
        </div>""", unsafe_allow_html=True)
    with b5:
        st.markdown("""<div class="badge">
            <div class="badge-num" style="color:#EF4444">≈ 0</div>
            <div class="badge-lbl">Pearson r:<br>Funding ↔ Success</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("&nbsp;", unsafe_allow_html=True)

    # ── Story ──────────────────────────────────────────────────────────────
    section_header("📖 The Story This Data Tells")
    st.markdown("""
<div class="story-box">
    A VC firm must decide where to deploy capital. Conventional wisdom says:
    <strong>invest in the biggest markets, pour money in, scale fast.</strong>
    This dataset of 5,000 global startups — spanning 22 years and 10 countries —
    tells a completely different story.
    <div class="callout">
        🔑 Pearson r between Total Funding and Success Score: <strong>r = +0.012</strong>
        — essentially zero. You cannot buy your way to startup success.
    </div>
    Instead, <strong>ecosystem fit</strong> — the specific combination of the right
    country and the right industry — is what separates winners from the rest.
    <strong>India's EdTech sector</strong> produces high-success startups at 47.7%,
    which is 1.45× the global average of 33%. This reflects a young digitally-native
    population of 600M+, COVID-driven demand for remote education, and government
    Digital India tailwinds all converging in one place at one time.
    <br><br>
    The second story is capital efficiency.
    <strong>Gaming earns $8.36M revenue per $1M raised.</strong>
    Logistics earns only $4.89M — a 71% gap on the same investment.
    For a VC deploying $100M, choosing Gaming over Logistics compounds to
    $347M more revenue across the portfolio.
</div>
""", unsafe_allow_html=True)

    # ── Charts ─────────────────────────────────────────────────────────────
    section_header("📊 Core Analysis Charts")
    c1, c2 = st.columns(2)
    with c1:
        chart(ch.industry_success_bar(fdf),  "ov_ind_success")
    with c2:
        chart(ch.funding_efficiency_bar(fdf), "ov_fund_eff")

    c3, c4 = st.columns(2)
    with c3:
        chart(ch.country_high_success_bar(fdf), "ov_cty_hs")
    with c4:
        chart(ch.exit_donut(fdf), "ov_exit")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 2 — INDUSTRY ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🏭 Industry Analysis":
    st.title("Industry Deep Dive")
    st.caption("Compare all 10 industries across success, efficiency, and exit metrics.")

    # ── Funding Stage Slicer ───────────────────────────────────────────────
    section_header("🎛️ Funding Stage Slicer — Updates KPIs below")
    col_st, col_info = st.columns([2, 3])
    with col_st:
        sel_stage = st.selectbox(
            "Funding Stage",
            ["All"] + pp.STAGES,
            key="ind_stage",
        )
    fdf_i = get_filtered_df(df, stage=sel_stage)

    with col_info:
        st.markdown(f"""
        <div style="display:flex;gap:24px;padding:14px;background:#1E293B;
             border-radius:8px;border:1px solid #334155;margin-top:4px">
          <div><div style="font-size:10px;color:#94A3B8">COUNT</div>
               <div style="font-size:20px;font-weight:700;color:#F1F5F9">{len(fdf_i):,}</div></div>
          <div><div style="font-size:10px;color:#94A3B8">AVG SUCCESS</div>
               <div style="font-size:20px;font-weight:700;color:#10B981">{fdf_i['Success Score'].mean():.2f}</div></div>
          <div><div style="font-size:10px;color:#94A3B8">HIGH SUCCESS</div>
               <div style="font-size:20px;font-weight:700;color:#F59E0B">{fdf_i['High_Success'].mean()*100:.1f}%</div></div>
          <div><div style="font-size:10px;color:#94A3B8">AVG FUNDING</div>
               <div style="font-size:20px;font-weight:700;color:#3B82F6">${fdf_i['Total Funding ($M)'].mean():.1f}M</div></div>
          <div><div style="font-size:10px;color:#94A3B8">AVG VALUATION</div>
               <div style="font-size:20px;font-weight:700;color:#8B5CF6">${fdf_i['Valuation ($B)'].mean():.1f}B</div></div>
        </div>""", unsafe_allow_html=True)

    st.markdown("&nbsp;", unsafe_allow_html=True)

    # ── Charts ─────────────────────────────────────────────────────────────
    section_header("📊 Industry Performance Charts")
    c1, c2 = st.columns(2)
    with c1:
        chart(ch.stage_success_valuation(fdf_i), "ind_stage_v")
    with c2:
        chart(ch.tech_stack_bar(fdf_i), "ind_tech")

    c3, c4 = st.columns(2)
    with c3:
        chart(ch.era_industry_grouped(fdf_i), "ind_era")
    with c4:
        chart(ch.correlation_heatmap(fdf_i), "ind_corr")

    # ── Comparison Table ───────────────────────────────────────────────────
    section_header("📋 Industry Comparison Table")

    is_filt = pp.get_industry_stats(fdf_i).sort_values("HighRate", ascending=False)

    def tier_tag(hr):
        if hr >= 0.34:  return '<span class="tag-g">Top Tier</span>'
        if hr >= 0.32:  return '<span class="tag-b">Mid Tier</span>'
        return                  '<span class="tag-r">Low Tier</span>'

    rows_html = ""
    for i, row in is_filt.iterrows():
        rows_html += f"""<tr>
            <td><b>{row['Industry']}</b></td>
            <td>{int(row['Count']):,}</td>
            <td>{row['AvgSuccess']:.2f}</td>
            <td>{row['HighRate']*100:.1f}%</td>
            <td>{row['AvgEfficiency']:.2f}×</td>
            <td>{row['IPORate']*100:.1f}%</td>
            <td>{row['AcqRate']*100:.1f}%</td>
            <td>{row['AvgFunding']:.1f}</td>
            <td>{tier_tag(row['HighRate'])}</td>
        </tr>"""

    st.markdown(f"""
    <table class="styled-table">
      <thead><tr>
        <th>Industry</th><th>Count</th><th>Avg Success</th>
        <th>High Success%</th><th>Fund Efficiency</th>
        <th>IPO Rate%</th><th>Acq Rate%</th>
        <th>Avg Funding $M</th><th>Tier</th>
      </tr></thead>
      <tbody>{rows_html}</tbody>
    </table>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 3 — COUNTRY ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🌍 Country Analysis":
    st.title("Country Ecosystem Analysis")
    st.caption("Which countries produce the most successful startups? Composite ecosystem scoring.")

    # ── Era Slicer ─────────────────────────────────────────────────────────
    section_header("🎛️ Founding Era Slicer — How did ecosystems evolve?")
    col_era, col_info2 = st.columns([2, 3])
    with col_era:
        sel_era = st.selectbox(
            "Founding Era",
            ["All"] + pp.ERAS,
            key="cty_era",
        )
    fdf_c = get_filtered_df(df, era=sel_era)

    with col_info2:
        st.markdown(f"""
        <div style="display:flex;gap:24px;padding:14px;background:#1E293B;
             border-radius:8px;border:1px solid #334155;margin-top:4px">
          <div><div style="font-size:10px;color:#94A3B8">STARTUPS</div>
               <div style="font-size:20px;font-weight:700;color:#F1F5F9">{len(fdf_c):,}</div></div>
          <div><div style="font-size:10px;color:#94A3B8">HIGH SUCCESS</div>
               <div style="font-size:20px;font-weight:700;color:#F59E0B">{fdf_c['High_Success'].mean()*100:.1f}%</div></div>
          <div><div style="font-size:10px;color:#94A3B8">AVG SUCCESS</div>
               <div style="font-size:20px;font-weight:700;color:#10B981">{fdf_c['Success Score'].mean():.2f}</div></div>
          <div><div style="font-size:10px;color:#94A3B8">AVG FUNDING</div>
               <div style="font-size:20px;font-weight:700;color:#3B82F6">${fdf_c['Total Funding ($M)'].mean():.1f}M</div></div>
        </div>""", unsafe_allow_html=True)

    st.markdown("&nbsp;", unsafe_allow_html=True)

    section_header("📊 Country Performance Charts")
    c1, c2 = st.columns(2)
    with c1:
        chart(ch.country_high_success_bar(fdf_c), "cty_hs")
    with c2:
        chart(ch.ecosystem_score_bar(cm), "cty_eco")

    section_header("🌐 Country × Industry Heatmap")
    chart(ch.country_heatmap(fdf_c), "cty_hm")

    # ── Country Table ──────────────────────────────────────────────────────
    section_header("📋 Country Ecosystem Health Table")
    cty_filt = pp.get_country_stats(fdf_c)
    cty_full = cty_filt.merge(
        cm[["Country","EcoScore10"]], on="Country", how="left"
    ).sort_values("EcoScore10", ascending=False).reset_index(drop=True)

    def rank_tag(i):
        if i == 0: return '<span class="tag-gd">🥇 Top</span>'
        if i == 1: return '<span class="tag-g">🥈 2nd</span>'
        if i == 2: return '<span class="tag-b">🥉 3rd</span>'
        return f'<span style="color:#94A3B8">#{i+1}</span>'

    rows_cty = ""
    for i, row in cty_full.iterrows():
        rows_cty += f"""<tr>
            <td><b>{row['Country']}</b></td>
            <td>{int(row['Count']):,}</td>
            <td>{row['AvgSuccess']:.2f}</td>
            <td>{row['HighRate']*100:.1f}%</td>
            <td>{row['IPORate']*100:.1f}%</td>
            <td>{row['AcqRate']*100:.1f}%</td>
            <td>{row.get('EcoScore10',0):.2f} / 10</td>
            <td>{rank_tag(i)}</td>
        </tr>"""

    st.markdown(f"""
    <table class="styled-table">
      <thead><tr>
        <th>Country</th><th>Count</th><th>Avg Success</th>
        <th>High Success%</th><th>IPO Rate%</th><th>Acq Rate%</th>
        <th>Ecosystem Score</th><th>Rank</th>
      </tr></thead>
      <tbody>{rows_cty}</tbody>
    </table>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 4 — TOP COMBINATIONS
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🏆 Top Combinations":
    st.title("Top Country × Industry Combinations")
    st.caption(
        "All 100 combinations ranked by High-Success Rate. "
        "#1 = India · EdTech at 47.7% — 1.45× the global average."
    )

    # Callout
    st.markdown("""
    <div class="story-box">
        <strong>Why does India · EdTech dominate?</strong> Three forces converged simultaneously:
        (1) India has 600M+ young users comfortable with mobile-first digital tools,
        (2) COVID-19 created an overnight demand surge for remote learning platforms,
        (3) Government Digital India funding reduced customer acquisition costs dramatically.
        <div class="callout">
            🏆 India · EdTech: 47.7% of startups achieve High Success (score ≥7) —
            vs the global average of 33%. That is 21 out of 44 startups in that segment.
        </div>
        France · FoodTech is second at 46.3%. The gap between #1 and #10 is 6+ percentage points —
        not noise, but a real structural difference in ecosystem dynamics.
    </div>
    """, unsafe_allow_html=True)

    # ── Charts ─────────────────────────────────────────────────────────────
    section_header("📊 Combination Analysis Charts")
    c1, c2 = st.columns(2)
    with c1:
        chart(ch.top_combos_bar(top_combos),    "cmb_bar")
    with c2:
        chart(ch.top_combos_bubble(top_combos), "cmb_bub")

    section_header("🗺️ Full Heatmap")
    chart(ch.country_heatmap(df), "cmb_hm")

    # ── Full Ranking Table ─────────────────────────────────────────────────
    section_header("📋 All 15 Top Combinations — Full Ranking")

    def signal_tag(r):
        if r >= 45:  return '<span class="tag-gd">★ Elite</span>'
        if r >= 43:  return '<span class="tag-g">Strong</span>'
        if r >= 40:  return '<span class="tag-b">Above avg</span>'
        return               '<span style="color:#94A3B8">Average</span>'

    rows_cmb = ""
    for i, row in top_combos.head(15).iterrows():
        rows_cmb += f"""<tr>
            <td style="color:{'#F59E0B' if i==0 else '#F1F5F9'};font-weight:{'700' if i==0 else '400'}">
                {'🥇 ' if i==0 else f'#{i+1}'}</td>
            <td><b>{row['Country']}</b></td>
            <td>{row['Industry']}</td>
            <td>{int(row['Count'])}</td>
            <td style="color:{'#F59E0B' if i==0 else '#F1F5F9'};font-weight:700">
                {row['HighRate_pct']:.1f}%</td>
            <td>{row['AvgSuccess']:.2f}</td>
            <td>${row['AvgFunding']:.1f}M</td>
            <td>{signal_tag(row['HighRate_pct'])}</td>
        </tr>"""

    st.markdown(f"""
    <table class="styled-table">
      <thead><tr>
        <th>Rank</th><th>Country</th><th>Industry</th><th>Count</th>
        <th>High Success%</th><th>Avg Success</th><th>Avg Funding</th><th>Signal</th>
      </tr></thead>
      <tbody>{rows_cmb}</tbody>
    </table>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 5 — TRENDS & EXIT
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📈 Trends & Exit":
    st.title("Temporal Trends & Exit Strategy Analysis")
    st.caption("How has startup success evolved over 22 years? What exit path correlates with higher success?")

    section_header("📅 Year-by-Year Success Trend (2000–2022)")
    chart(ch.year_trend_dual(df), "trn_yr")

    st.markdown("""
    <div class="story-box">
        <strong>The Maturity Effect:</strong> Startups founded in 2011–2015 show the highest average
        success scores. This is not because those years produced better founders — it is because those
        startups have had 9–13 years to mature, scale, and demonstrate performance.
        A 2020 startup evaluated today is only 4 years old.
        <div class="callout">
            ⚠️ Implication for VCs: Do not penalise recent startups for low current scores.
            Invest early (Seed/Series A) in the right ecosystems and hold for maturity.
        </div>
        The slight dip in 2021–2022 is consistent with younger startups not yet having had time
        to demonstrate full performance — not a signal of ecosystem weakness.
    </div>
    """, unsafe_allow_html=True)

    section_header("🚪 Exit Strategy Analysis")
    c1, c2 = st.columns(2)
    with c1:
        chart(ch.exit_success_grouped(df), "trn_exit")
    with c2:
        chart(ch.exit_donut(df), "trn_donut")

    section_header("📊 Funding Stage Breakdown")
    c3, c4 = st.columns(2)
    with c3:
        chart(ch.funding_stage_high_success(df), "trn_stage_hr")
    with c4:
        chart(ch.success_score_distribution(df), "trn_dist")

    st.markdown("""
    <div class="story-box">
        <strong>The Dual-Exit Signal:</strong> Startups that achieved <strong>both</strong>
        an acquisition AND an IPO score 5.01 average — above IPO-only (4.96), Acquired-only (4.94),
        and Neither (4.95). Companies that attract strategic buyers AND public markets
        simultaneously are the top quartile of value creators.
        <br><br>
        <strong>Seed Stage Surprise:</strong> Seed-stage startups score the highest average success
        (5.03) of all funding stages — higher even than IPO-stage companies (4.97).
        This suggests that the most successful companies either never needed late-stage rounds
        (organic growth), or that early-stage quality is a stronger predictor than funding stage.
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 6 — PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🔬 Preprocessing":
    st.title("Data Preprocessing Pipeline")
    st.caption("Every step documented — from raw CSV to analysis-ready dataset.")

    # ── Raw Profile ────────────────────────────────────────────────────────
    section_header("📁 Raw Data Profile")
    p1, p2, p3, p4, p5 = st.columns(5)
    with p1: kpi("Original Rows",    "5,000",   "#3B82F6")
    with p2: kpi("Original Columns", "15",      "#10B981")
    with p3: kpi("Null Values",       "0",       "#10B981", "Complete dataset")
    with p4: kpi("After Engineering", "22",      "#F59E0B", "7 new features")
    with p5: kpi("Year Span",         "22 yrs",  "#8B5CF6", "2000–2022")

    st.markdown("&nbsp;", unsafe_allow_html=True)

    # ── Pipeline Steps ─────────────────────────────────────────────────────
    section_header("⚙️ 8-Step Preprocessing Pipeline")

    for step in pipe_log:
        status_color = {
            "✅ Pass": "#10B981", "✅ Done": "#10B981",
            "✅ Pass ": "#10B981","✅ Balanced": "#10B981",
            "✅ Retained": "#F59E0B","✅ Key Finding": "#3B82F6",
        }.get(step["status"], "#94A3B8")

        with st.container():
            cols = st.columns([0.06, 0.94])
            with cols[0]:
                st.markdown(
                    f'<div style="width:28px;height:28px;border-radius:50%;background:#3B82F6;'
                    f'color:#fff;font-size:12px;font-weight:700;display:flex;align-items:center;'
                    f'justify-content:center;margin-top:8px">'
                    f'{pipe_log.index(step)+1}</div>',
                    unsafe_allow_html=True,
                )
            with cols[1]:
                st.markdown(f"**{step['step']}**")
                st.markdown(f"<span style='color:#94A3B8;font-size:12px'>`{step['action']}`</span>",
                            unsafe_allow_html=True)
                st.markdown(f"<span style='color:{status_color};font-size:12px'>→ {step['result']}</span>",
                            unsafe_allow_html=True)
                st.markdown(f"<span style='background:{status_color}22;color:{status_color};"
                            f"padding:2px 8px;border-radius:4px;font-size:10px;font-weight:600'>"
                            f"{step['status']}</span>",
                            unsafe_allow_html=True)
            st.markdown('<hr style="border-color:#334155;margin:8px 0">', unsafe_allow_html=True)

    # ── Correlation Table ──────────────────────────────────────────────────
    section_header("📐 Correlation Analysis Results")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Pearson r vs Success Score — All values near zero**")
        corr_df = corr.reset_index()
        corr_df.columns = ["Variable", "Pearson r"]
        corr_df["Strength"] = corr_df["Pearson r"].abs().apply(
            lambda v: "Strong (|r|>0.5)" if v > 0.5
                      else "Moderate (|r|>0.3)" if v > 0.3
                      else "Negligible (|r|<0.1)"
        )
        corr_df = corr_df.sort_values("Pearson r", key=abs, ascending=False)

        rows_corr = ""
        for _, row in corr_df.iterrows():
            colour = "#EF4444" if abs(row["Pearson r"]) < 0.1 else "#F59E0B"
            rows_corr += f"""<tr>
                <td>{row['Variable']}</td>
                <td style="color:{colour};font-weight:600">{row['Pearson r']:+.3f}</td>
                <td><span class="tag-r">{row['Strength']}</span></td>
            </tr>"""
        st.markdown(f"""
        <table class="styled-table">
          <thead><tr><th>Variable</th><th>Pearson r</th><th>Strength</th></tr></thead>
          <tbody>{rows_corr}</tbody>
        </table>""", unsafe_allow_html=True)

    with c2:
        chart(ch.correlation_heatmap(df), "pre_corr")

    # ── Feature Engineering Table ─────────────────────────────────────────
    section_header("🔧 Engineered Features")
    feats = [
        ("Funding_Efficiency",    "Annual Revenue ($M) ÷ Total Funding ($M)",
         "Revenue earned per $1M raised. Higher = better capital efficiency."),
        ("Revenue_per_Employee",  "Annual Revenue ($M) × 1,000,000 ÷ Employees",
         "How much revenue each employee generates."),
        ("Startup_Age",           "2024 − Founded Year",
         "Company age. Controls for maturity in trend analysis."),
        ("High_Success",          "1 if Success Score ≥ 7, else 0",
         "Binary flag for above-threshold performance. Used for rate calculations."),
        ("Success_Tier",          "pd.cut(score, [0,3,6,9], labels=['Low','Medium','High'])",
         "Groups the 1–9 score into 3 business-relevant tiers."),
        ("Era",                   "pd.cut(Founded Year, [1999,2005,2010,2015,2022])",
         "Groups startups into 4 founding eras for time-series analysis."),
        ("Exit_Status",           "IF Acquired AND IPO → Both, else individual",
         "Captures all 4 exit combinations for exit-strategy analysis."),
    ]
    feat_html = ""
    for name, formula, purpose in feats:
        feat_html += f"""<tr>
            <td><b style="color:#3B82F6">{name}</b></td>
            <td><code style="background:#0F172A;padding:2px 6px;border-radius:3px;
                font-size:11px;color:#A78BFA">{formula}</code></td>
            <td style="color:#94A3B8">{purpose}</td>
        </tr>"""
    st.markdown(f"""
    <table class="styled-table">
      <thead><tr><th>Feature Name</th><th>Formula / Logic</th><th>Purpose</th></tr></thead>
      <tbody>{feat_html}</tbody>
    </table>""", unsafe_allow_html=True)

    # ── Data Sample ────────────────────────────────────────────────────────
    section_header("🗄️ Processed Dataset Preview (First 50 Rows)")
    display_cols = [
        "Startup Name", "Founded Year", "Country", "Industry",
        "Funding Stage", "Total Funding ($M)", "Annual Revenue ($M)",
        "Success Score", "Success_Tier", "Funding_Efficiency",
        "Exit_Status", "Era", "High_Success"
    ]
    st.dataframe(
        df[display_cols].head(50),
        use_container_width=True,
        height=380,
    )

    # ── Limitations ────────────────────────────────────────────────────────
    section_header("⚠️ Honest Limitations")
    st.markdown("""
    <div class="story-box" style="border-left-color:#F59E0B">
        <strong>1. Near-zero correlations</strong> are characteristic of a structured/synthetic dataset.
        In real-world data, some financial metrics (e.g. revenue growth rate) would show moderate correlation.
        <br><br>
        <strong>2. Causation ≠ Correlation.</strong> India·EdTech having 47.7% high-success rate
        does not prove that being in India <em>causes</em> EdTech success. It shows historical
        association in this dataset.
        <br><br>
        <strong>3. Missing variables:</strong> Founder quality, team size dynamics, market timing,
        and macroeconomic conditions are absent. These would likely be the strongest real-world predictors.
        <br><br>
        <strong>4. Revenue snapshot:</strong> Only annual revenue is captured, not growth rate.
        A startup growing 300% YoY looks identical to a flat one — this understates
        the quality of recent high-growth companies.
    </div>
    """, unsafe_allow_html=True)
