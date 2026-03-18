
## Project Structure

```
startup_dashboard/
├── app.py              # Main Streamlit application (all 6 pages)
├── preprocessing.py    # Full data pipeline — 8 documented steps
├── charts.py           # All Plotly chart builders (11 charts)
├── data.csv            # Dataset: 5,000 startups, 22 variables
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

---

## How to Run

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Run the app
```bash
streamlit run app.py
```

### Step 3 — Open in browser
Streamlit will print a local URL like `http://localhost:8501` — open it.

---

## What Is Inside

### 6 Pages (navigate from sidebar)

| Page | Content |
|------|---------|
| 📊 Overview | Country × Industry dual slicer · 5 KPI cards · Insight badges · Story narrative · 4 charts |
| 🏭 Industry Analysis | Funding Stage slicer · Stage KPIs · 4 charts · Sortable comparison table |
| 🌍 Country Analysis | Era slicer · Era KPIs · Heatmap · Ecosystem score bar · Country table |
| 🏆 Top Combinations | Top 10 bubble chart · Bar chart · Full heatmap · 15-row ranking table |
| 📈 Trends & Exit | Year trend (dual axis) · Exit analysis · Stage breakdown · Distribution |
| 🔬 Preprocessing | 8-step pipeline log · Correlation table · Feature engineering table · Data preview |

---

## Preprocessing Pipeline (8 Steps)

1. **Load Raw CSV** — Read 5,000 rows × 15 columns
2. **Null Audit** — df.isnull().sum() — result: 0 nulls
3. **Data Type Validation** — Check 8 numeric dtypes
4. **Outlier Detection (IQR)** — Q1−1.5×IQR to Q3+1.5×IQR fences
5. **Distribution Check** — Success Score histogram (near-uniform)
6. **Feature Engineering** — 7 new derived columns
7. **Composite Ecosystem Score** — MinMax normalization, 5-metric weighted score per country
8. **Correlation Analysis** — Pearson r vs Success Score (all near zero)

---

## Key Findings

| Finding | Data Point |
|---------|-----------|
| #1 Country-Industry | India · EdTech = **47.7%** high-success rate |
| vs Global Average | **1.45×** the global average of 33% |
| Best Capital Efficiency | Gaming = **8.36×** revenue per $1M invested |
| Worst Capital Efficiency | Logistics = **4.89×** (71% gap vs Gaming) |
| Top Country (Success) | France = **5.13** avg success score |
| Top Industry (Success) | Tech = **5.20** avg success score |
| Funding ↔ Success Correlation | r = **+0.012** (essentially zero) |
| Dual-Exit Success | Both Acq+IPO = **5.01** avg (highest of all exit types) |

---

## 3 Strategic Recommendations

**R1 — INVEST:** Launch an India·EdTech Priority Fund — 15–20% of new fund capital at Seed/Series A

**R2 — SCREEN:** Adopt Funding Efficiency (≥5×) as mandatory investment criterion. Prioritise Gaming > FoodTech > Healthcare > Tech. De-prioritise Logistics.

**R3 — DIVERSIFY:** Target Dual-Exit startups + allocate 10% to Australian (35.6%) and Canadian (35.1%) ecosystems — under-invested relative to their success rates.

---

## Tools Used
- Python 3.11+
- Streamlit 1.28+
- Plotly 5.18+
- Pandas 2.0+
- NumPy 1.24+
