"""Generate static PNG screenshots of key dashboard charts for the README."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import os

os.makedirs("screenshots", exist_ok=True)

# ── Theme ──────────────────────────────────────────────────────────────────────
PURPLE   = "#6366f1"
INDIGO   = "#818cf8"
TEAL     = "#14b8a6"
ORANGE   = "#f59e0b"
RED      = "#ef4444"
GREEN    = "#10b981"
PINK     = "#ec4899"
BLUE     = "#3b82f6"
BG_DARK  = "#0f1117"
BG_CARD  = "#1e2130"
GRID     = "#2e3250"
TEXT     = "#e2e8f0"

SEGMENT_COLORS = {
    "Champions":           "#6366f1",
    "Loyal customers":     "#14b8a6",
    "At risk":             "#f59e0b",
    "New customers":       "#3b82f6",
    "Lost":                "#ef4444",
    "Can't lose them":     "#ec4899",
    "Potential loyalists": "#10b981",
    "Needs attention":     "#f97316",
}

LAYOUT = dict(
    paper_bgcolor=BG_DARK,
    plot_bgcolor=BG_CARD,
    font=dict(color=TEXT, family="Inter, sans-serif", size=14),
    xaxis=dict(gridcolor=GRID, linecolor=GRID, tickcolor=GRID),
    yaxis=dict(gridcolor=GRID, linecolor=GRID, tickcolor=GRID),
    margin=dict(l=20, r=20, t=50, b=20),
)

W, H = 1100, 500

# ── Data ───────────────────────────────────────────────────────────────────────
master    = pd.read_parquet("processed/master.parquet")
delivered = pd.read_parquet("processed/delivered.parquet")
rfm       = pd.read_parquet("processed/rfm.parquet")

master["order_purchase_timestamp"]    = pd.to_datetime(master["order_purchase_timestamp"])
delivered["order_purchase_timestamp"] = pd.to_datetime(delivered["order_purchase_timestamp"])

# ── 1. Revenue Trend ──────────────────────────────────────────────────────────
monthly = (
    master[master["order_status"] == "delivered"]
    .set_index("order_purchase_timestamp")
    .resample("ME")["gross_revenue"]
    .agg(revenue="sum", orders="count")
    .reset_index()
)
monthly = monthly[monthly["order_purchase_timestamp"] < "2018-09-01"]

fig = make_subplots(specs=[[{"secondary_y": True}]])
fig.add_trace(
    go.Bar(x=monthly["order_purchase_timestamp"], y=monthly["revenue"],
           marker_color=PURPLE, opacity=0.75, name="Revenue (R$)"),
    secondary_y=False,
)
fig.add_trace(
    go.Scatter(x=monthly["order_purchase_timestamp"], y=monthly["orders"],
               line=dict(color=TEAL, width=2.5), mode="lines+markers",
               marker=dict(size=6), name="Order Count"),
    secondary_y=True,
)
fig.update_layout(**LAYOUT, height=H, width=W,
                  title=dict(text="Monthly Revenue & Order Volume", font=dict(size=18, color=TEXT)))
fig.update_yaxes(title_text="Revenue (R$)", secondary_y=False, gridcolor=GRID)
fig.update_yaxes(title_text="Orders", secondary_y=True, gridcolor=GRID, showgrid=False)
fig.update_layout(legend=dict(orientation="h", y=1.12, bgcolor="rgba(0,0,0,0)"))
fig.write_image("screenshots/01_revenue_trend.png", scale=2)
print("  1/6  revenue_trend")

# ── 2. Top Categories ────────────────────────────────────────────────────────
cat_agg = (
    delivered.groupby("main_category")
    .agg(revenue=("gross_revenue", "sum"),
         orders=("order_id", "count"),
         avg_order=("gross_revenue", "mean"))
    .sort_values("revenue", ascending=False)
    .head(15)
    .reset_index()
)
cat_agg["main_category"] = cat_agg["main_category"].str.replace("_", " ").str.title()
cat_sorted = cat_agg.sort_values("revenue")

fig2 = go.Figure(
    go.Bar(y=cat_sorted["main_category"], x=cat_sorted["revenue"],
           orientation="h",
           marker=dict(color=cat_sorted["revenue"],
                       colorscale=[[0, "#2e3250"], [1, PURPLE]], line_width=0))
)
fig2.update_layout(**LAYOUT, height=H, width=W, showlegend=False,
                   title=dict(text="Top 15 Product Categories by Revenue", font=dict(size=18, color=TEXT)))
fig2.write_image("screenshots/02_top_categories.png", scale=2)
print("  2/6  top_categories")

# ── 3. Delivery vs Review ────────────────────────────────────────────────────
delivery_agg = (
    delivered.dropna(subset=["delivery_status"])
    .groupby("delivery_status")
    .agg(orders=("order_id", "count"), avg_review=("review_score", "mean"))
    .reset_index()
)
STATUS_ORDER = ["Early", "On time", "Late"]
delivery_agg["delivery_status"] = pd.Categorical(
    delivery_agg["delivery_status"], categories=STATUS_ORDER, ordered=True
)
delivery_agg = delivery_agg.sort_values("delivery_status").reset_index(drop=True)
STATUS_COLORS = {"Early": GREEN, "On time": BLUE, "Late": RED}

fig3 = make_subplots(rows=1, cols=2, subplot_titles=["Orders by Delivery Status", "Avg Review by Delivery Status"],
                      horizontal_spacing=0.12)
fig3.add_trace(
    go.Bar(x=delivery_agg["delivery_status"].astype(str), y=delivery_agg["orders"],
           marker_color=[STATUS_COLORS[s] for s in delivery_agg["delivery_status"]],
           text=delivery_agg["orders"].apply(lambda v: f"{v:,}"),
           textposition="outside", textfont=dict(color=TEXT)),
    row=1, col=1,
)
fig3.add_trace(
    go.Bar(x=delivery_agg["delivery_status"].astype(str), y=delivery_agg["avg_review"],
           marker_color=[STATUS_COLORS[s] for s in delivery_agg["delivery_status"]],
           text=delivery_agg["avg_review"].apply(lambda v: f"{v:.2f}★"),
           textposition="outside", textfont=dict(color=TEXT)),
    row=1, col=2,
)
fig3.update_layout(**LAYOUT, height=H, width=W, showlegend=False,
                   title=dict(text="Delivery Performance → Customer Satisfaction", font=dict(size=18, color=TEXT)))
for ann in fig3.layout.annotations:
    ann.font.color = TEXT
fig3.update_xaxes(gridcolor=GRID)
fig3.update_yaxes(gridcolor=GRID)
fig3.write_image("screenshots/03_delivery_impact.png", scale=2)
print("  3/6  delivery_impact")

# ── 4. Geographic ─────────────────────────────────────────────────────────────
state_rev = (
    master.groupby("customer_state")["gross_revenue"]
    .sum().reset_index()
    .sort_values("gross_revenue", ascending=True)
    .tail(15)
)
state_rev.columns = ["state", "revenue"]
fig4 = px.bar(state_rev, x="revenue", y="state", orientation="h",
              color="revenue",
              color_continuous_scale=[[0, "#2e3250"], [0.5, INDIGO], [1, PURPLE]],
              text=state_rev["revenue"].apply(lambda v: f"R$ {v/1e6:.2f}M"))
fig4.update_traces(textposition="outside", textfont=dict(color=TEXT))
fig4.update_layout(**LAYOUT, height=H, width=W, coloraxis_showscale=False,
                   title=dict(text="Top 15 States by Revenue", font=dict(size=18, color=TEXT)))
fig4.write_image("screenshots/04_geographic.png", scale=2)
print("  4/6  geographic")

# ── 5. RFM Scatter ────────────────────────────────────────────────────────────
sample = rfm.sample(min(8000, len(rfm)), random_state=42)
fig5 = px.scatter(
    sample, x="recency", y="monetary", color="segment",
    color_discrete_map=SEGMENT_COLORS, opacity=0.65,
    labels={"recency": "Days Since Last Purchase", "monetary": "Total Spend (R$)", "segment": "Segment"},
)
fig5.update_traces(marker=dict(size=4))
fig5.update_layout(**LAYOUT, height=H, width=W,
                   title=dict(text="RFM Customer Map — Recency vs Monetary", font=dict(size=18, color=TEXT)))
fig5.update_yaxes(range=[0, 3000])
fig5.update_layout(legend=dict(orientation="h", y=-0.15, bgcolor="rgba(0,0,0,0)", font_size=11))
fig5.write_image("screenshots/05_rfm_scatter.png", scale=2)
print("  5/6  rfm_scatter")

# ── 6. Cohort Heatmap ────────────────────────────────────────────────────────
delivered["cohort_month"] = (
    delivered.groupby("customer_unique_id")["order_purchase_timestamp"]
    .transform("min").dt.to_period("M")
)
delivered["order_month"]   = delivered["order_purchase_timestamp"].dt.to_period("M")
delivered["period_number"] = (delivered["order_month"] - delivered["cohort_month"]).apply(lambda x: x.n)

cohort_counts = (
    delivered.groupby(["cohort_month", "period_number"])["customer_unique_id"]
    .nunique().reset_index()
)
cohort_pivot = cohort_counts.pivot(index="cohort_month", columns="period_number", values="customer_unique_id")
cohort_pct = (cohort_pivot.divide(cohort_pivot[0], axis=0) * 100).round(1)

cohort_display = cohort_pct.iloc[:20, :13].copy()
cohort_display.index = cohort_display.index.astype(str)
cohort_display.columns = [f"M+{c}" for c in cohort_display.columns]

text_values = cohort_display.copy().astype(object)
text_values[cohort_display.isna()] = ""

fig6 = go.Figure(
    go.Heatmap(
        z=cohort_display.values, x=cohort_display.columns.tolist(),
        y=cohort_display.index.tolist(),
        colorscale=[
            [0.0, "#0f1117"], [0.01, "#1a1d2e"], [0.05, "#2e1065"],
            [0.10, "#4c1d95"], [0.20, "#6d28d9"], [0.40, "#7c3aed"],
            [0.60, "#8b5cf6"], [0.80, "#a78bfa"], [1.0, "#c4b5fd"],
        ],
        zmin=0, zmax=30,
        text=text_values.values, texttemplate="%{text}",
        textfont=dict(size=9, color="white"),
        hoverongaps=False, showscale=True,
        colorbar=dict(title=dict(text="Retention %", font=dict(color=TEXT)),
                      tickfont=dict(color=TEXT), bgcolor="rgba(0,0,0,0)"),
    )
)
fig6.update_layout(
    paper_bgcolor=BG_DARK, plot_bgcolor=BG_DARK, height=H, width=W,
    font=dict(color=TEXT, family="Inter, sans-serif"),
    xaxis=dict(title="Months since first purchase", tickcolor=GRID, gridcolor="rgba(0,0,0,0)"),
    yaxis=dict(title="Cohort", tickcolor=GRID, gridcolor="rgba(0,0,0,0)", autorange="reversed"),
    margin=dict(l=20, r=20, t=50, b=20),
    title=dict(text="Cohort Retention Heatmap (%)", font=dict(size=18, color=TEXT)),
)
fig6.write_image("screenshots/06_cohort_heatmap.png", scale=2)
print("  6/6  cohort_heatmap")

print("\nAll screenshots saved to screenshots/")
