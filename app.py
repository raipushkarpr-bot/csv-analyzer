"""
app.py — Streamlit Dashboard for CSV Analyzer
"""
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import json
import os
import sys
import io
from pathlib import Path

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CSV Analyzer Pro",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

.main { background: #0a0e1a; color: #e8eaf0; }
[data-testid="stSidebar"] { background: #0f1628 !important; border-right: 1px solid #1e2d4a; }
[data-testid="stSidebar"] * { color: #c8d0e0 !important; }

.metric-card {
    background: linear-gradient(135deg, #111827 0%, #1a2540 100%);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 12px;
    box-shadow: 0 4px 24px rgba(0,0,0,0.3);
}
.metric-card .label {
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #4a7ab5;
    margin-bottom: 6px;
}
.metric-card .value {
    font-size: 32px;
    font-weight: 600;
    color: #7eb8f7;
    line-height: 1.1;
}
.metric-card .sub {
    font-size: 12px;
    color: #4a5568;
    margin-top: 4px;
}

.section-header {
    font-family: 'Space Mono', monospace;
    font-size: 12px;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: #4a7ab5;
    border-bottom: 1px solid #1e3a5f;
    padding-bottom: 8px;
    margin: 28px 0 16px 0;
}

.badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 600;
    font-family: 'Space Mono', monospace;
}
.badge-num { background: #1a3a5c; color: #7eb8f7; border: 1px solid #2a5a8c; }
.badge-cat { background: #1a3a2c; color: #7ef7b8; border: 1px solid #2a6a4c; }
.badge-warn { background: #3a2a1a; color: #f7b87e; border: 1px solid #6a4a2a; }
.badge-ok { background: #1a3a2c; color: #7ef7a0; border: 1px solid #2a6a3c; }

.insight-card {
    background: #0f1628;
    border-left: 3px solid #378ADD;
    border-radius: 0 8px 8px 0;
    padding: 12px 16px;
    margin: 8px 0;
    font-size: 14px;
    color: #c8d0e0;
}
.insight-warn { border-left-color: #D85A30; }
.insight-ok   { border-left-color: #1D9E75; }

.hero-title {
    font-family: 'Space Mono', monospace;
    font-size: 42px;
    font-weight: 700;
    background: linear-gradient(135deg, #7eb8f7 0%, #1D9E75 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.1;
    margin-bottom: 8px;
}
.hero-sub { color: #4a5568; font-size: 16px; margin-bottom: 32px; }

stButton > button {
    background: linear-gradient(135deg, #1a4a8c, #0d7a5f) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 12px !important;
    letter-spacing: 1px !important;
}
</style>
""", unsafe_allow_html=True)

# ── Helpers ───────────────────────────────────────────────────────────────────
PALETTE = ["#378ADD","#1D9E75","#D85A30","#D4537E","#7F77DD","#BA7517","#E24B4A","#888780"]

def dark_fig(w=10, h=4):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor("#0a0e1a")
    ax.set_facecolor("#0f1628")
    ax.tick_params(colors="#6b7898")
    ax.xaxis.label.set_color("#6b7898")
    ax.yaxis.label.set_color("#6b7898")
    ax.title.set_color("#c8d0e0")
    for spine in ax.spines.values():
        spine.set_edgecolor("#1e2d4a")
    return fig, ax

def multi_dark_fig(rows, cols, w=14, h=4):
    fig, axes = plt.subplots(rows, cols, figsize=(w, h * rows))
    fig.patch.set_facecolor("#0a0e1a")
    axes_flat = np.array(axes).flatten() if rows * cols > 1 else [axes]
    for ax in axes_flat:
        ax.set_facecolor("#0f1628")
        ax.tick_params(colors="#6b7898")
        for spine in ax.spines.values():
            spine.set_edgecolor("#1e2d4a")
    return fig, axes_flat

def generate_ai_insights(df, summary):
    insights = []
    num_cols = summary["numeric_columns"]
    cat_cols = summary["categorical_columns"]

    # Missing value insights
    total_missing = sum(summary["missing_before"].values())
    if total_missing == 0:
        insights.append(("ok", "✓ No missing values detected — dataset is complete."))
    else:
        pct = total_missing / (summary["rows_original"] * len(df.columns)) * 100
        insights.append(("warn", f"⚠ {total_missing:,} missing values ({pct:.1f}% of all cells) were detected and treated."))

    # Duplicates
    if summary["duplicates"] > 0:
        insights.append(("warn", f"⚠ {summary['duplicates']} duplicate rows found — consider deduplication before modeling."))
    else:
        insights.append(("ok", "✓ No duplicate rows detected."))

    # Correlation insights
    if len(num_cols) >= 2:
        corr = df[num_cols].corr().abs()
        np.fill_diagonal(corr.values, 0)
        max_corr = corr.max().max()
        if max_corr > 0.9:
            pair = corr.stack().idxmax()
            insights.append(("warn", f"⚠ Very high correlation ({max_corr:.2f}) between '{pair[0]}' and '{pair[1]}' — possible multicollinearity."))
        elif max_corr > 0.7:
            insights.append(("info", f"ℹ Moderate-high correlation ({max_corr:.2f}) detected between some numeric columns."))

    # Skewness
    for col in num_cols:
        try:
            skew = df[col].skew()
            if abs(skew) > 2:
                insights.append(("warn", f"⚠ Column '{col}' is highly skewed (skewness={skew:.2f}) — consider log transformation."))
        except Exception:
            pass

    # Cardinality
    for col in cat_cols:
        n_unique = df[col].nunique()
        if n_unique > 50:
            insights.append(("warn", f"⚠ '{col}' has {n_unique} unique values — high cardinality, may need encoding strategy."))
        elif n_unique == 1:
            insights.append(("warn", f"⚠ '{col}' has only 1 unique value — zero variance, consider dropping."))

    # Size insight
    if summary["rows_original"] > 100_000:
        insights.append(("info", f"ℹ Large dataset ({summary['rows_original']:,} rows) — sampling recommended for visualisation."))

    if not insights:
        insights.append(("ok", "✓ Dataset looks healthy with no major issues detected."))

    return insights


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙ Settings")
    strategy = st.selectbox(
        "Missing Value Strategy",
        ["auto", "mean", "median", "mode", "ffill", "bfill", "drop", "none"],
        index=0,
        help="How to handle missing values in the dataset"
    )
    top_n = st.slider("Top N categorical values", 3, 20, 5)
    sep = st.text_input("CSV Separator", value=",", max_chars=3)
    encoding = st.selectbox("Encoding", ["utf-8", "latin-1", "utf-8-sig", "cp1252"])
    show_raw = st.checkbox("Show raw data preview", value=True)
    st.markdown("---")
    st.markdown("**CSV Analyzer Pro** v2.0")
    st.markdown("Built with Streamlit + pandas")


# ── Main ──────────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">CSV Analyzer Pro</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Upload any CSV — get instant analysis, visualizations & AI insights</div>', unsafe_allow_html=True)

uploaded = st.file_uploader("Drop your CSV file here", type=["csv", "tsv"], label_visibility="collapsed")

if uploaded is None:
    # Landing state
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="metric-card"><div class="label">Analyses</div><div class="value">∞</div><div class="sub">Unlimited CSV files</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="metric-card"><div class="label">Charts</div><div class="value">4+</div><div class="sub">Auto-generated visuals</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="metric-card"><div class="label">Insights</div><div class="value">AI</div><div class="sub">Smart recommendations</div></div>', unsafe_allow_html=True)

    st.info("👆 Upload a CSV file using the box above to get started.")
    st.stop()

# ── Load & Process ────────────────────────────────────────────────────────────
try:
    df_raw = pd.read_csv(uploaded, sep=sep, encoding=encoding, low_memory=False)
except Exception as e:
    st.error(f"Failed to read file: {e}")
    st.stop()

if df_raw.empty:
    st.error("The uploaded file is empty or has no parseable rows.")
    st.stop()

# Handle missing values
HIGH_MISS = 60.0
missing_before = df_raw.isnull().sum().to_dict()
df = df_raw.copy()
mv_report = []

if strategy == "drop":
    rows_before = len(df)
    df = df.dropna().reset_index(drop=True)
    mv_report.append({"action": "drop_rows", "rows_dropped": rows_before - len(df), "rows_remaining": len(df)})
elif strategy != "none":
    for col in df.columns[df.isnull().any()]:
        n = df[col].isnull().sum()
        pct = n / len(df) * 100
        if pct > HIGH_MISS:
            df.drop(columns=[col], inplace=True)
            mv_report.append({"column": col, "action": "dropped_column", "pct": round(pct,1)})
            continue
        if df[col].dtype.kind in "biufc":  # numeric
            if strategy in ("auto","median"):   fv = df[col].median()
            elif strategy == "mean":            fv = df[col].mean()
            elif strategy == "mode":            fv = df[col].mode().iloc[0] if not df[col].mode().empty else 0
            elif strategy == "ffill":           df[col] = df[col].ffill().bfill(); continue
            elif strategy == "bfill":           df[col] = df[col].bfill().ffill(); continue
            else:                               fv = df[col].median()
            df[col] = df[col].fillna(fv if not pd.isna(fv) else 0)
        else:
            if strategy in ("ffill",):  df[col] = df[col].ffill().fillna("Unknown"); continue
            if strategy in ("bfill",):  df[col] = df[col].bfill().fillna("Unknown"); continue
            fv = df[col].mode().iloc[0] if not df[col].mode().empty else "Unknown"
            df[col] = df[col].fillna(fv)

num_cols = df.select_dtypes(include="number").columns.tolist()
cat_cols = df.select_dtypes(include=["object","category"]).columns.tolist()

summary = {
    "file": uploaded.name,
    "rows_original": len(df_raw),
    "rows_after": len(df),
    "columns": len(df.columns),
    "column_names": df.columns.tolist(),
    "numeric_columns": num_cols,
    "categorical_columns": cat_cols,
    "missing_before": missing_before,
    "missing_after": df.isnull().sum().to_dict(),
    "mv_strategy": strategy,
    "mv_report": mv_report,
    "duplicates": int(df.duplicated().sum()),
    "numeric_stats": df[num_cols].describe().to_dict() if num_cols else {},
    "top_categoricals": {c: df[c].value_counts().head(top_n).to_dict() for c in cat_cols},
}

# ── KPI Row ───────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Overview</div>', unsafe_allow_html=True)
k1, k2, k3, k4, k5 = st.columns(5)
total_missing = sum(v for v in missing_before.values() if v > 0)
miss_pct = total_missing / (summary["rows_original"] * len(df_raw.columns)) * 100 if total_missing else 0

k1.markdown(f'<div class="metric-card"><div class="label">Rows</div><div class="value">{summary["rows_original"]:,}</div><div class="sub">→ {summary["rows_after"]:,} after clean</div></div>', unsafe_allow_html=True)
k2.markdown(f'<div class="metric-card"><div class="label">Columns</div><div class="value">{summary["columns"]}</div><div class="sub">{len(num_cols)} numeric · {len(cat_cols)} categorical</div></div>', unsafe_allow_html=True)
k3.markdown(f'<div class="metric-card"><div class="label">Missing</div><div class="value">{miss_pct:.1f}%</div><div class="sub">{total_missing:,} cells affected</div></div>', unsafe_allow_html=True)
k4.markdown(f'<div class="metric-card"><div class="label">Duplicates</div><div class="value">{summary["duplicates"]}</div><div class="sub">{"⚠ found" if summary["duplicates"] else "✓ none"}</div></div>', unsafe_allow_html=True)
k5.markdown(f'<div class="metric-card"><div class="label">Strategy</div><div class="value" style="font-size:20px">{strategy}</div><div class="sub">MV treatment</div></div>', unsafe_allow_html=True)

# ── Raw preview ───────────────────────────────────────────────────────────────
if show_raw:
    st.markdown('<div class="section-header">Data Preview</div>', unsafe_allow_html=True)
    st.dataframe(df.head(50), use_container_width=True, height=280)

# ── Column overview ───────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Column Summary</div>', unsafe_allow_html=True)
col_rows = []
for col in df.columns:
    dtype = str(df[col].dtype)
    kind = "Numeric" if col in num_cols else "Categorical"
    n_miss_before = missing_before.get(col, 0)
    n_miss_after = df[col].isnull().sum()
    n_unique = df[col].nunique()
    col_rows.append({"Column": col, "Type": kind, "Dtype": dtype,
                     "Missing Before": n_miss_before, "Missing After": n_miss_after,
                     "Unique Values": n_unique})
st.dataframe(pd.DataFrame(col_rows), use_container_width=True, height=250)

# ── Charts ────────────────────────────────────────────────────────────────────
tabs = st.tabs(["📈 Distributions", "🔥 Correlation", "🏷 Categoricals", "🩹 Missing Values", "🤖 AI Insights"])

# Tab 1 — Distributions
with tabs[0]:
    if not num_cols:
        st.info("No numeric columns found.")
    else:
        n = len(num_cols)
        cols_per_row = min(3, n)
        rows = (n + cols_per_row - 1) // cols_per_row
        fig, axes = multi_dark_fig(rows, cols_per_row, w=14, h=3.5)
        for i, col in enumerate(num_cols):
            ax = axes[i]
            data = df[col].dropna()
            ax.hist(data, bins=min(30, max(5, len(data)//20)),
                    color=PALETTE[i % len(PALETTE)], edgecolor="#0a0e1a", linewidth=0.5)
            ax.set_title(col, color="#c8d0e0", fontsize=11)
            ax.set_xlabel("Value", color="#6b7898", fontsize=9)
            ax.set_ylabel("Count", color="#6b7898", fontsize=9)
            ax.grid(axis="y", linestyle="--", alpha=0.2, color="#1e2d4a")
        for j in range(n, len(axes)):
            axes[j].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

# Tab 2 — Correlation
with tabs[1]:
    if len(num_cols) < 2:
        st.info("Need at least 2 numeric columns for correlation.")
    else:
        corr = df[num_cols].corr()
        n = len(num_cols)
        fig, ax = dark_fig(max(7, n), max(5, n-1))
        im = ax.imshow(corr.values, cmap="RdYlBu", vmin=-1, vmax=1, aspect="auto")
        plt.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels(num_cols, rotation=45, ha="right", fontsize=9, color="#c8d0e0")
        ax.set_yticklabels(num_cols, fontsize=9, color="#c8d0e0")
        for i in range(n):
            for j in range(n):
                val = corr.iloc[i, j]
                if not pd.isna(val):
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                            fontsize=8, color="white" if abs(val) > 0.6 else "#c8d0e0")
        ax.set_title("Pearson Correlation Matrix", color="#c8d0e0", fontsize=13, fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

# Tab 3 — Categoricals
with tabs[2]:
    if not cat_cols:
        st.info("No categorical columns found.")
    else:
        cols_to_show = cat_cols[:4]
        n = len(cols_to_show)
        cols_grid = min(2, n)
        rows = (n + cols_grid - 1) // cols_grid
        fig, axes = multi_dark_fig(rows, cols_grid, w=13, h=4)
        for i, col in enumerate(cols_to_show):
            ax = axes[i]
            vc = df[col].value_counts().head(top_n)
            ax.barh(vc.index.astype(str)[::-1], vc.values[::-1],
                    color=PALETTE[i % len(PALETTE)], edgecolor="#0a0e1a")
            ax.set_title(col, color="#c8d0e0", fontsize=11)
            ax.set_xlabel("Count", color="#6b7898", fontsize=9)
            ax.grid(axis="x", linestyle="--", alpha=0.2, color="#1e2d4a")
        for j in range(n, len(axes)):
            axes[j].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

# Tab 4 — Missing values
with tabs[3]:
    missing_cols = {k: v for k, v in missing_before.items() if v > 0}
    if not missing_cols:
        st.success("✓ No missing values in this dataset.")
    else:
        cols_mv = list(missing_cols.keys())
        before_pct = [missing_cols[c] / summary["rows_original"] * 100 for c in cols_mv]
        after_pct  = [summary["missing_after"].get(c, 0) / summary["rows_original"] * 100 for c in cols_mv]
        x, bw = np.arange(len(cols_mv)), 0.35
        fig, ax = dark_fig(max(8, len(cols_mv)*1.5), 5)
        ax.bar(x - bw/2, before_pct, bw, label="Before", color="#E24B4A", edgecolor="#0a0e1a")
        ax.bar(x + bw/2, after_pct,  bw, label="After",  color="#1D9E75", edgecolor="#0a0e1a")
        ax.set_xticks(x)
        ax.set_xticklabels(cols_mv, rotation=30, ha="right", color="#c8d0e0")
        ax.set_ylabel("Missing (%)", color="#6b7898")
        ax.set_title("Missing Values: Before vs After Treatment", color="#c8d0e0", fontsize=13)
        ax.legend(facecolor="#0f1628", labelcolor="#c8d0e0")
        ax.grid(axis="y", linestyle="--", alpha=0.2, color="#1e2d4a")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

# Tab 5 — AI Insights
with tabs[4]:
    st.markdown('<div class="section-header">AI-Generated Insights</div>', unsafe_allow_html=True)
    insights = generate_ai_insights(df, summary)
    for kind, msg in insights:
        css_class = "insight-ok" if kind == "ok" else "insight-warn" if kind == "warn" else "insight-card"
        st.markdown(f'<div class="insight-card {css_class}">{msg}</div>', unsafe_allow_html=True)

    if num_cols:
        st.markdown('<div class="section-header">Numeric Statistics</div>', unsafe_allow_html=True)
        st.dataframe(df[num_cols].describe().round(3), use_container_width=True)

    if cat_cols:
        st.markdown('<div class="section-header">Categorical Frequencies</div>', unsafe_allow_html=True)
        for col, counts in summary["top_categoricals"].items():
            with st.expander(f"{col} — top {top_n} values"):
                st.bar_chart(pd.Series(counts))

# ── Export ────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Export</div>', unsafe_allow_html=True)
e1, e2, e3 = st.columns(3)

with e1:
    csv_bytes = df.to_csv(index=False).encode()
    st.download_button("⬇ Download Cleaned CSV", csv_bytes,
                       file_name=f"cleaned_{uploaded.name}", mime="text/csv")
with e2:
    json_bytes = json.dumps(summary, indent=2, default=str).encode()
    st.download_button("⬇ Download JSON Summary", json_bytes,
                       file_name="analysis_summary.json", mime="application/json")
with e3:
    if num_cols:
        stats_csv = df[num_cols].describe().round(3).to_csv().encode()
        st.download_button("⬇ Download Stats Report", stats_csv,
                           file_name="numeric_stats.csv", mime="text/csv")
