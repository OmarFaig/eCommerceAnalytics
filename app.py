import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Olist E-Commerce Analytics",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0f1117; }

    /* Sidebar */
    [data-testid="stSidebar"] { background-color: #1a1d27; }

    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: #1e2130;
        border: 1px solid #2e3250;
        border-radius: 12px;
        padding: 16px 20px;
    }
    [data-testid="stMetricLabel"] { color: #9ca3af !important; font-size: 0.85rem !important; }
    [data-testid="stMetricValue"] { color: #f9fafb !important; font-size: 1.6rem !important; font-weight: 700 !important; }
    [data-testid="stMetricDelta"] { font-size: 0.8rem !important; }

    /* Section headers */
    .section-header {
        font-size: 1.05rem;
        font-weight: 600;
        color: #c9d1d9;
        border-left: 4px solid #6366f1;
        padding-left: 10px;
        margin: 24px 0 12px 0;
    }

    /* Insight boxes */
    .insight-box {
        background: linear-gradient(135deg, #1e2130 0%, #252840 100%);
        border: 1px solid #374151;
        border-radius: 10px;
        padding: 14px 18px;
        margin: 8px 0;
        font-size: 0.9rem;
        color: #d1d5db;
        line-height: 1.6;
    }
    .insight-box strong { color: #818cf8; }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background-color: #1e2130;
        border-radius: 8px;
        color: #9ca3af;
        padding: 8px 18px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #6366f1 !important;
        color: white !important;
    }

    /* Divider */
    hr { border-color: #2e3250; }

    /* Plotly chart container */
    .js-plotly-plot { border-radius: 12px; }
</style>
""", unsafe_allow_html=True)

# ── Colour palette ─────────────────────────────────────────────────────────────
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

PLOTLY_LAYOUT = dict(
    paper_bgcolor=BG_DARK,
    plot_bgcolor=BG_CARD,
    font=dict(color=TEXT, family="Inter, sans-serif"),
    xaxis=dict(gridcolor=GRID, linecolor=GRID, tickcolor=GRID),
    yaxis=dict(gridcolor=GRID, linecolor=GRID, tickcolor=GRID),
    margin=dict(l=10, r=10, t=40, b=10),
)
LEGEND_STYLE = dict(bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT))

# ── Data loading ───────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    master   = pd.read_parquet("processed/master.parquet")
    delivered = pd.read_parquet("processed/delivered.parquet")
    rfm      = pd.read_parquet("processed/rfm.parquet")

    master["order_purchase_timestamp"]    = pd.to_datetime(master["order_purchase_timestamp"])
    delivered["order_purchase_timestamp"] = pd.to_datetime(delivered["order_purchase_timestamp"])

    # cohort computation
    delivered["cohort_month"] = (
        delivered.groupby("customer_unique_id")["order_purchase_timestamp"]
        .transform("min").dt.to_period("M")
    )
    delivered["order_month"]   = delivered["order_purchase_timestamp"].dt.to_period("M")
    delivered["period_number"] = (
        delivered["order_month"] - delivered["cohort_month"]
    ).apply(lambda x: x.n)

    cohort_counts = (
        delivered.groupby(["cohort_month", "period_number"])["customer_unique_id"]
        .nunique().reset_index()
    )
    cohort_pivot = cohort_counts.pivot(
        index="cohort_month", columns="period_number", values="customer_unique_id"
    )
    cohort_pct = (cohort_pivot.divide(cohort_pivot[0], axis=0) * 100).round(1)

    return master, delivered, rfm, cohort_pct


@st.cache_data
def load_forecast():
    import json
    fc_results = pd.read_parquet("processed/forecast_results.parquet")
    fc_history = pd.read_parquet("processed/forecast_history.parquet")
    fc_shap = pd.read_parquet("processed/forecast_shap_importance.parquet")
    with open("processed/forecast_metrics.json") as f:
        fc_metrics = json.load(f)
    return fc_results, fc_history, fc_shap, fc_metrics


master, delivered, rfm, cohort_pct = load_data()
fc_results, fc_history, fc_shap, fc_metrics = load_forecast()

# ── Pre-computed aggregates ────────────────────────────────────────────────────
total_revenue  = master["gross_revenue"].sum()
total_orders   = len(master)
unique_customers = master["customer_unique_id"].nunique()
avg_review     = master["review_score"].mean()
avg_order_val  = master["gross_revenue"].mean()

# Monthly series (delivered only for cleaner trend)
monthly = (
    master[master["order_status"] == "delivered"]
    .set_index("order_purchase_timestamp")
    .resample("ME")["gross_revenue"]
    .agg(revenue="sum", orders="count")
    .reset_index()
)
monthly = monthly[monthly["order_purchase_timestamp"] < "2018-09-01"]   # trim tail

# Category aggregates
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

# Delivery / review
delivery_agg = (
    delivered.dropna(subset=["delivery_status"])
    .groupby("delivery_status")
    .agg(orders=("order_id", "count"),
         avg_review=("review_score", "mean"))
    .reset_index()
)
STATUS_ORDER = ["Early", "On time", "Late"]
delivery_agg["delivery_status"] = pd.Categorical(
    delivery_agg["delivery_status"], categories=STATUS_ORDER, ordered=True
)
delivery_agg = delivery_agg.sort_values("delivery_status").reset_index(drop=True)

# Hourly + dow
hourly = master.groupby("purchase_hour")["order_id"].count().reset_index()
hourly.columns = ["hour", "orders"]
DOW_ORDER = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
dow = master.groupby("purchase_dayofweek")["order_id"].count().reset_index()
dow.columns = ["day", "orders"]
dow["day"] = pd.Categorical(dow["day"], categories=DOW_ORDER, ordered=True)
dow = dow.sort_values("day")

# State revenue
state_rev = (
    master.groupby("customer_state")["gross_revenue"]
    .sum().reset_index()
    .sort_values("gross_revenue", ascending=False)
    .head(15)
)
state_rev.columns = ["state", "revenue"]

# Payment mix
pay_mix = master.groupby("payment_type")["order_id"].count().reset_index()
pay_mix.columns = ["type", "count"]
pay_mix["type"] = pay_mix["type"].str.replace("_", " ").str.title()
pay_mix = pay_mix[pay_mix["type"] != "Not Defined"]

# RFM segments
seg_summary = (
    rfm.groupby("segment")
    .agg(customers=("customer_unique_id", "count"),
         avg_recency=("recency", "mean"),
         avg_frequency=("frequency", "mean"),
         avg_monetary=("monetary", "mean"))
    .reset_index()
    .sort_values("customers", ascending=False)
)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛒 Olist Analytics")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["📊 Overview", "📈 Revenue & Trends", "📦 Product Categories",
         "🚚 Delivery Performance", "🗺️ Geographic Analysis",
         "🎯 RFM Segmentation", "🔄 Cohort Analysis", "🔮 Revenue Forecasting"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.78rem; color:#6b7280; line-height:1.8'>
    <b style='color:#9ca3af'>Dataset</b><br>
    Olist Brazilian E-Commerce<br>
    99k orders · 2016 – 2018<br><br>
    <b style='color:#9ca3af'>Built with</b><br>
    Python · Pandas · Plotly<br>Streamlit<br>
    PyTorch · Darts · Scikit-learn · SHAP
    </div>
    """, unsafe_allow_html=True)

# ── Helper ─────────────────────────────────────────────────────────────────────
def section(title):
    st.markdown(f'<div class="section-header">{title}</div>', unsafe_allow_html=True)

def insight(text):
    st.markdown(f'<div class="insight-box">{text}</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "📊 Overview":
    st.title("📊 E-Commerce Intelligence Dashboard")
    st.markdown(
        "<span style='color:#9ca3af; font-size:0.95rem'>"
        "Olist Brazilian marketplace · Sept 2016 → Aug 2018 · 99k orders"
        "</span>", unsafe_allow_html=True
    )
    st.markdown("")

    # KPI row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Revenue", f"R$ {total_revenue/1e6:.2f}M")
    c2.metric("Total Orders",  f"{total_orders:,}")
    c3.metric("Unique Customers", f"{unique_customers:,}")
    c4.metric("Avg Order Value", f"R$ {avg_order_val:.0f}")
    c5.metric("Avg Review Score", f"{avg_review:.2f} / 5")

    st.markdown("")
    col_l, col_r = st.columns([3, 2])

    with col_l:
        section("Monthly Revenue (Delivered Orders)")
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(
            go.Scatter(x=monthly["order_purchase_timestamp"], y=monthly["revenue"],
                       fill="tozeroy", fillcolor="rgba(99,102,241,0.15)",
                       line=dict(color=PURPLE, width=2.5),
                       name="Revenue (R$)"),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(x=monthly["order_purchase_timestamp"], y=monthly["orders"],
                       line=dict(color=TEAL, width=1.8, dash="dot"),
                       name="Orders"),
            secondary_y=True,
        )
        fig.update_layout(**PLOTLY_LAYOUT, height=300)
        fig.update_layout(legend=dict(orientation="h", y=1.12, bgcolor="rgba(0,0,0,0)"))
        fig.update_yaxes(title_text="Revenue (R$)", secondary_y=False,
                         gridcolor=GRID, tickcolor=GRID)
        fig.update_yaxes(title_text="Orders", secondary_y=True,
                         gridcolor=GRID, tickcolor=GRID)
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        section("Customer Segments")
        seg_plot = seg_summary.copy()
        seg_plot["color"] = seg_plot["segment"].map(SEGMENT_COLORS)
        fig2 = px.bar(
            seg_plot, x="customers", y="segment",
            orientation="h",
            color="segment",
            color_discrete_map=SEGMENT_COLORS,
            text="customers",
        )
        fig2.update_traces(texttemplate="%{text:,}", textposition="outside",
                           textfont=dict(size=11, color=TEXT))
        fig2.update_layout(**PLOTLY_LAYOUT, height=300, showlegend=False)
        fig2.update_yaxes(categoryorder="total ascending")
        fig2.update_xaxes(gridcolor=GRID)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("")
    section("Key Business Insights")
    r1c1, r1c2, r1c3 = st.columns(3)
    with r1c1:
        insight("🚚 <strong>Delivery is the #1 satisfaction driver</strong><br>"
                "Late deliveries average <strong>1.86★</strong> vs <strong>4.31★</strong> for early — a 2.5× gap.")
    with r1c2:
        insight("📍 <strong>Concentrated geographic risk</strong><br>"
                "São Paulo + Rio de Janeiro account for <strong>54% of revenue</strong>.")
    with r1c3:
        insight("🔄 <strong>Low repeat-purchase rate</strong><br>"
                "Only <strong>~10%</strong> of customers return in Month 1 — loyalty programme opportunity.")

    r2c1, r2c2, r2c3 = st.columns(3)
    with r2c1:
        insight("🛍️ <strong>Black Friday 3× spike</strong><br>"
                "November 2017 drove 3× the average monthly revenue — Q4 logistics must scale.")
    with r2c2:
        insight("⏰ <strong>Optimal engagement window</strong><br>"
                "Peak orders hit <strong>Monday–Tuesday at 20:00–21:00</strong> — ideal for push/email campaigns.")
    with r2c3:
        insight("🏆 <strong>Champions are rare & valuable</strong><br>"
                "7% of customers generate <strong>13% of revenue</strong> — prioritise retention for this tier.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — REVENUE & TRENDS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Revenue & Trends":
    st.title("📈 Revenue & Purchase Trends")

    section("Monthly Revenue vs Order Volume")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(x=monthly["order_purchase_timestamp"], y=monthly["revenue"],
               marker_color=PURPLE, opacity=0.75, name="Revenue (R$)"),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=monthly["order_purchase_timestamp"], y=monthly["orders"],
                   line=dict(color=TEAL, width=2.5),
                   mode="lines+markers",
                   marker=dict(size=6),
                   name="Order Count"),
        secondary_y=True,
    )
    fig.update_layout(**PLOTLY_LAYOUT, height=380)
    fig.update_yaxes(title_text="Revenue (R$)", secondary_y=False, gridcolor=GRID)
    fig.update_yaxes(title_text="Orders", secondary_y=True, gridcolor=GRID, showgrid=False)
    st.plotly_chart(fig, use_container_width=True)
    insight("📌 Revenue grew <strong>3×</strong> from Q1 2017 to Aug 2018. "
            "November 2017 (Black Friday) was the single strongest month, followed by a brief dip before recovering.")

    col1, col2 = st.columns(2)

    with col1:
        section("Orders by Hour of Day")
        fig_h = px.bar(
            hourly, x="hour", y="orders",
            color="orders",
            color_continuous_scale=[[0, "#1e2130"], [0.5, INDIGO], [1, PURPLE]],
            labels={"hour": "Hour (24h)", "orders": "Orders"},
        )
        fig_h.update_layout(**PLOTLY_LAYOUT, height=300,
                             coloraxis_showscale=False)
        fig_h.update_traces(marker_line_width=0)
        st.plotly_chart(fig_h, use_container_width=True)
        insight("⏰ Peak purchasing is <strong>20:00–21:00</strong> — after-work browsing converts to sales.")

    with col2:
        section("Orders by Day of Week")
        fig_d = px.bar(
            dow, x="day", y="orders",
            color="orders",
            color_continuous_scale=[[0, "#1e2130"], [0.5, TEAL], [1, GREEN]],
            labels={"day": "Day", "orders": "Orders"},
        )
        fig_d.update_layout(**PLOTLY_LAYOUT, height=300,
                             coloraxis_showscale=False)
        fig_d.update_traces(marker_line_width=0)
        st.plotly_chart(fig_d, use_container_width=True)
        insight("📅 <strong>Monday</strong> is the strongest day — weekend browsing converts on Monday. Saturday is the weakest.")

    section("Payment Method Mix")
    fig_pay = px.pie(
        pay_mix, values="count", names="type",
        color_discrete_sequence=[PURPLE, TEAL, ORANGE, PINK],
        hole=0.55,
    )
    fig_pay.update_layout(**PLOTLY_LAYOUT, height=320)
    fig_pay.update_layout(legend=dict(orientation="h", y=-0.1, bgcolor="rgba(0,0,0,0)"))
    fig_pay.update_traces(textinfo="percent+label", textfont_size=13)
    st.plotly_chart(fig_pay, use_container_width=True)
    insight("💳 <strong>Credit card</strong> dominates at 76% of transactions. "
            "Boleto (local bank slip) is second at 20%, highlighting the importance of local payment options.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — PRODUCT CATEGORIES
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📦 Product Categories":
    st.title("📦 Product Category Analysis")

    section("Top 15 Categories — Revenue, Orders & Avg Order Value")

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["Total Revenue (R$)", "Average Order Value (R$)"],
        horizontal_spacing=0.12,
    )
    # Revenue bar (sorted)
    cat_sorted = cat_agg.sort_values("revenue")
    fig.add_trace(
        go.Bar(y=cat_sorted["main_category"], x=cat_sorted["revenue"],
               orientation="h",
               marker=dict(
                   color=cat_sorted["revenue"],
                   colorscale=[[0, "#2e3250"], [1, PURPLE]],
                   line_width=0,
               ),
               name="Revenue"),
        row=1, col=1,
    )
    # AOV bar
    cat_aov = cat_agg.sort_values("avg_order")
    fig.add_trace(
        go.Bar(y=cat_aov["main_category"], x=cat_aov["avg_order"],
               orientation="h",
               marker=dict(
                   color=cat_aov["avg_order"],
                   colorscale=[[0, "#2e3250"], [1, TEAL]],
                   line_width=0,
               ),
               name="AOV"),
        row=1, col=2,
    )
    fig.update_layout(**PLOTLY_LAYOUT, height=520, showlegend=False)
    for ann in fig.layout.annotations:
        ann.font.color = TEXT
    fig.update_xaxes(gridcolor=GRID)
    fig.update_yaxes(gridcolor=GRID)
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        insight("🏆 <strong>Health & Beauty</strong> leads in total revenue (R$ 1.4M), "
                "driven by high order volume across a broad customer base.")
    with col2:
        insight("💎 <strong>Watches & Gifts</strong> has the highest average order value (R$ 231), "
                "indicating a premium-spending segment worth nurturing.")

    section("Order Volume vs Revenue Bubble Chart")
    bubble = cat_agg.copy()
    fig_b = px.scatter(
        bubble, x="orders", y="revenue",
        size="avg_order", color="main_category",
        text="main_category",
        labels={"orders": "Order Count", "revenue": "Revenue (R$)", "avg_order": "Avg Order Value"},
        size_max=55,
        color_discrete_sequence=px.colors.qualitative.Pastel,
    )
    fig_b.update_traces(textposition="top center", textfont=dict(size=10, color=TEXT))
    fig_b.update_layout(**PLOTLY_LAYOUT, height=420, showlegend=False)
    st.plotly_chart(fig_b, use_container_width=True)
    insight("📊 Bubble size = average order value. Categories in the <strong>upper-right quadrant</strong> "
            "(high volume + high revenue) are the biggest business drivers. "
            "Large bubbles on the left edge are <strong>high-value niche</strong> categories.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — DELIVERY PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🚚 Delivery Performance":
    st.title("🚚 Delivery Performance & Customer Satisfaction")

    STATUS_COLORS = {"Early": GREEN, "On time": BLUE, "Late": RED}

    col1, col2 = st.columns(2)

    with col1:
        section("Orders by Delivery Status")
        fig_ds = px.bar(
            delivery_agg, x="delivery_status", y="orders",
            color="delivery_status",
            color_discrete_map=STATUS_COLORS,
            text="orders",
            labels={"delivery_status": "Delivery Status", "orders": "Number of Orders"},
        )
        fig_ds.update_traces(texttemplate="%{text:,}", textposition="outside",
                              textfont=dict(color=TEXT))
        fig_ds.update_layout(**PLOTLY_LAYOUT, height=340, showlegend=False)
        st.plotly_chart(fig_ds, use_container_width=True)

    with col2:
        section("Avg Review Score by Delivery Status")
        fig_rev = px.bar(
            delivery_agg, x="delivery_status", y="avg_review",
            color="delivery_status",
            color_discrete_map=STATUS_COLORS,
            text="avg_review",
            labels={"delivery_status": "Delivery Status", "avg_review": "Avg Review Score"},
        )
        fig_rev.update_traces(texttemplate="%{text:.2f}★", textposition="outside",
                              textfont=dict(color=TEXT))
        fig_rev.update_layout(**PLOTLY_LAYOUT, height=340, showlegend=False)
        fig_rev.update_yaxes(range=[0, 5.2])
        st.plotly_chart(fig_rev, use_container_width=True)

    insight("🔥 <strong>Late deliveries score just 1.86★ on average</strong> — the single largest controllable "
            "driver of negative reviews. With only 4.9% late rate, fixing this would meaningfully lift the overall "
            "4.09★ platform average.")

    section("Delivery Days Distribution (Early vs On Time vs Late)")
    violin_data = delivered[delivered["delivery_days"].between(0, 60)].dropna(subset=["delivery_days", "delivery_status"])
    fig_box = px.violin(
        violin_data,
        x="delivery_status", y="delivery_days",
        color="delivery_status",
        color_discrete_map=STATUS_COLORS,
        box=True, points=False,
        category_orders={"delivery_status": STATUS_ORDER},
        labels={"delivery_days": "Days to Deliver", "delivery_status": "Delivery Status"},
    )
    fig_box.update_layout(**PLOTLY_LAYOUT, height=380, showlegend=False)
    st.plotly_chart(fig_box, use_container_width=True)

    section("Review Score Distribution")
    rev_dist = master["review_score"].value_counts().sort_index().reset_index()
    rev_dist.columns = ["score", "count"]
    rev_dist["score"] = rev_dist["score"].astype(int)
    rev_dist["pct"] = rev_dist["count"] / rev_dist["count"].sum() * 100
    STAR_COLORS = {1: RED, 2: ORANGE, 3: "#eab308", 4: TEAL, 5: GREEN}
    fig_stars = px.bar(
        rev_dist, x="score", y="count",
        color="score",
        color_discrete_map=STAR_COLORS,
        text="pct",
        labels={"score": "Review Score (Stars)", "count": "Number of Reviews"},
    )
    fig_stars.update_traces(texttemplate="%{text:.1f}%", textposition="outside",
                            textfont=dict(color=TEXT))
    fig_stars.update_layout(**PLOTLY_LAYOUT, height=320, showlegend=False)
    fig_stars.update_xaxes(tickvals=[1,2,3,4,5], ticktext=["1★","2★","3★","4★","5★"])
    st.plotly_chart(fig_stars, use_container_width=True)
    insight("⭐ <strong>57% of reviews are 5-star</strong> and the platform average is 4.09★. "
            "Reducing late deliveries is the fastest lever to push this even higher.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — GEOGRAPHIC ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🗺️ Geographic Analysis":
    st.title("🗺️ Geographic Revenue Analysis")

    section("Top 15 States by Revenue")
    state_plot = state_rev.copy()
    state_plot["revenue_M"] = state_plot["revenue"] / 1e6
    state_plot["pct"] = state_plot["revenue"] / state_plot["revenue"].sum() * 100
    state_plot_sorted = state_plot.sort_values("revenue_M")

    fig_state = px.bar(
        state_plot_sorted, x="revenue_M", y="state",
        orientation="h",
        color="revenue_M",
        color_continuous_scale=[[0, "#2e3250"], [0.5, INDIGO], [1, PURPLE]],
        text="revenue_M",
        labels={"revenue_M": "Revenue (R$ M)", "state": "State"},
    )
    fig_state.update_traces(texttemplate="R$ %{text:.2f}M", textposition="outside",
                            textfont=dict(color=TEXT))
    fig_state.update_layout(**PLOTLY_LAYOUT, height=480, coloraxis_showscale=False)
    st.plotly_chart(fig_state, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        section("Revenue Share — Top States")
        sp_rj_pct = state_plot[state_plot["state"].isin(["SP","RJ"])]["pct"].sum()
        others_pct = state_plot[~state_plot["state"].isin(["SP","RJ"])]["pct"].sum()
        pie_data = pd.DataFrame({
            "group": ["São Paulo (SP)", "Rio de Janeiro (RJ)"] +
                     state_plot[~state_plot["state"].isin(["SP","RJ"])]["state"].tolist(),
            "pct": state_plot[state_plot["state"].isin(["SP"])]["pct"].tolist() +
                   state_plot[state_plot["state"].isin(["RJ"])]["pct"].tolist() +
                   state_plot[~state_plot["state"].isin(["SP","RJ"])]["pct"].tolist()
        })
        fig_pie = px.pie(
            pie_data, values="pct", names="group",
            hole=0.5,
            color_discrete_sequence=[PURPLE, INDIGO, TEAL, BLUE, GREEN,
                                      ORANGE, PINK, RED, "#8b5cf6",
                                      "#06b6d4", "#84cc16", "#f97316",
                                      "#a78bfa", "#34d399", "#fbbf24"],
        )
        fig_pie.update_layout(**PLOTLY_LAYOUT, height=360)
        fig_pie.update_layout(legend=dict(orientation="v", x=1.02))
        fig_pie.update_traces(textinfo="percent", textfont_size=12)
        st.plotly_chart(fig_pie, use_container_width=True)

    with col2:
        section("State Revenue Summary")
        display = state_plot[["state","revenue_M","pct"]].copy()
        display.columns = ["State", "Revenue (R$ M)", "Share (%)"]
        display["Revenue (R$ M)"] = display["Revenue (R$ M)"].round(2)
        display["Share (%)"] = display["Share (%)"].round(1)
        display = display.reset_index(drop=True)
        st.dataframe(
            display.style
            .background_gradient(subset=["Revenue (R$ M)"], cmap="Purples")
            .format({"Revenue (R$ M)": "{:.2f}", "Share (%)": "{:.1f}%"}),
            use_container_width=True,
            height=360,
        )

    insight("📍 <strong>São Paulo alone accounts for ~42% of revenue</strong>. "
            "States like Bahia (BA), Paraná (PR), and Minas Gerais (MG) represent meaningful "
            "expansion opportunities with growing urban middle-class populations.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 6 — RFM SEGMENTATION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🎯 RFM Segmentation":
    st.title("🎯 RFM Customer Segmentation")
    st.markdown(
        "<span style='color:#9ca3af; font-size:0.9rem'>"
        "Recency · Frequency · Monetary value — 93,358 customers scored on quintiles (1–5)"
        "</span>", unsafe_allow_html=True
    )
    st.markdown("")

    # KPI row
    champ = seg_summary[seg_summary["segment"] == "Champions"].iloc[0]
    at_risk = seg_summary[seg_summary["segment"] == "At risk"].iloc[0]
    lost = seg_summary[seg_summary["segment"] == "Lost"].iloc[0]
    loyal = seg_summary[seg_summary["segment"] == "Loyal customers"].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Champions", f"{int(champ['customers']):,}", f"R$ {champ['avg_monetary']:.0f} avg spend")
    c2.metric("Loyal Customers", f"{int(loyal['customers']):,}", f"R$ {loyal['avg_monetary']:.0f} avg spend")
    c3.metric("At Risk", f"{int(at_risk['customers']):,}", f"{at_risk['avg_recency']:.0f}d since last order")
    c4.metric("Lost", f"{int(lost['customers']):,}", f"{lost['avg_recency']:.0f}d since last order")

    st.markdown("")
    col1, col2 = st.columns([3, 2])

    with col1:
        section("Customer Map — Recency vs Monetary Value")
        sample = rfm.sample(min(8000, len(rfm)), random_state=42)
        fig_sc = px.scatter(
            sample, x="recency", y="monetary",
            color="segment",
            color_discrete_map=SEGMENT_COLORS,
            opacity=0.65,
            size_max=8,
            labels={"recency": "Days Since Last Purchase (lower = more recent)",
                    "monetary": "Total Spend (R$)", "segment": "Segment"},
            hover_data={"recency": True, "monetary": ":.0f",
                        "frequency": True, "segment": True},
        )
        fig_sc.update_traces(marker=dict(size=4))
        fig_sc.update_layout(**PLOTLY_LAYOUT, height=420)
        fig_sc.update_yaxes(range=[0, 3000])
        fig_sc.update_layout(legend=dict(orientation="h", y=-0.18, bgcolor="rgba(0,0,0,0)", font_size=11))
        st.plotly_chart(fig_sc, use_container_width=True)

    with col2:
        section("Segment Sizes — Treemap")
        seg_tree = seg_summary.copy()
        seg_tree["label"] = seg_tree.apply(
            lambda r: f"{r['segment']}<br>{int(r['customers']):,}", axis=1
        )
        fig_tree = px.treemap(
            seg_tree, path=["segment"], values="customers",
            color="segment",
            color_discrete_map=SEGMENT_COLORS,
        )
        fig_tree.update_traces(textinfo="label+percent root",
                               textfont=dict(size=13, color="white"),
                               marker_line_width=2,
                               marker_line_color=BG_DARK)
        fig_tree.update_layout(paper_bgcolor=BG_DARK, margin=dict(l=0,r=0,t=10,b=0),
                               height=420)
        st.plotly_chart(fig_tree, use_container_width=True)

    section("Segment Deep-Dive")
    seg_display = seg_summary.copy()
    seg_display["avg_recency"]   = seg_display["avg_recency"].round(0).astype(int)
    seg_display["avg_frequency"] = seg_display["avg_frequency"].round(2)
    seg_display["avg_monetary"]  = seg_display["avg_monetary"].round(0).astype(int)
    seg_display.columns = ["Segment", "Customers", "Avg Recency (days)",
                           "Avg Frequency", "Avg Monetary (R$)"]
    st.dataframe(
        seg_display.style
        .background_gradient(subset=["Customers"], cmap="Purples")
        .background_gradient(subset=["Avg Monetary (R$)"], cmap="Greens")
        .format({"Customers": "{:,}", "Avg Monetary (R$)": "R$ {:,}"}),
        use_container_width=True,
    )

    st.markdown("")
    r1, r2 = st.columns(2)
    with r1:
        insight("🏆 <strong>Champions (7% of base)</strong> generate 13% of revenue with avg R$ 312 spend. "
                "Win-back campaigns and VIP perks here deliver the highest ROI.")
    with r2:
        insight("⚠️ <strong>At Risk (14%)</strong> haven't ordered in ~13 months but historically spent R$ 244 avg. "
                "Targeted re-engagement before they fully churn is a high-value play.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 7 — COHORT ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔄 Cohort Analysis":
    st.title("🔄 Cohort Retention Analysis")
    st.markdown(
        "<span style='color:#9ca3af; font-size:0.9rem'>"
        "% of each monthly cohort still purchasing N months after their first order"
        "</span>", unsafe_allow_html=True
    )
    st.markdown("")

    # Trim to meaningful range
    cohort_display = cohort_pct.iloc[:20, :13].copy()
    cohort_display.index = cohort_display.index.astype(str)
    cohort_display.columns = [f"M+{c}" for c in cohort_display.columns]

    section("Cohort Retention Heatmap (%)")
    # Replace NaN with empty string for display, keep NaN in z for color
    z_values = cohort_display.values
    text_values = cohort_display.copy()
    text_values = text_values.round(1).astype(object)
    text_values[cohort_display.isna()] = ""

    fig_hm = go.Figure(
        go.Heatmap(
            z=z_values,
            x=cohort_display.columns.tolist(),
            y=cohort_display.index.tolist(),
            colorscale=[
                [0.0,  "#0f1117"],
                [0.01, "#1a1d2e"],
                [0.05, "#2e1065"],
                [0.10, "#4c1d95"],
                [0.20, "#6d28d9"],
                [0.40, "#7c3aed"],
                [0.60, "#8b5cf6"],
                [0.80, "#a78bfa"],
                [1.0,  "#c4b5fd"],
            ],
            zmin=0, zmax=30,
            text=text_values.values,
            texttemplate="%{text}",
            textfont=dict(size=10, color="white"),
            hoverongaps=False,
            showscale=True,
            colorbar=dict(
                title=dict(text="Retention %", font=dict(color=TEXT)),
                tickfont=dict(color=TEXT),
                bgcolor="rgba(0,0,0,0)",
            ),
        )
    )
    fig_hm.update_layout(
        paper_bgcolor=BG_DARK,
        plot_bgcolor=BG_DARK,
        height=560,
        font=dict(color=TEXT, family="Inter, sans-serif"),
        xaxis=dict(title="Months since first purchase", tickcolor=GRID,
                   side="bottom", gridcolor="rgba(0,0,0,0)"),
        yaxis=dict(title="Cohort (first-purchase month)", tickcolor=GRID,
                   gridcolor="rgba(0,0,0,0)", autorange="reversed"),
        margin=dict(l=20, r=20, t=20, b=20),
    )
    st.plotly_chart(fig_hm, use_container_width=True)

    # Avg retention line
    section("Average Retention Rate by Month")
    avg_ret = cohort_display.mean(skipna=True).reset_index()
    avg_ret.columns = ["month", "avg_retention"]
    avg_ret = avg_ret[avg_ret["month"] != "M+0"]
    avg_ret = avg_ret.dropna(subset=["avg_retention"])

    fig_ret = px.line(
        avg_ret, x="month", y="avg_retention",
        markers=True,
        labels={"month": "Month", "avg_retention": "Avg Retention (%)"},
        color_discrete_sequence=[PURPLE],
    )
    fig_ret.add_hline(y=avg_ret["avg_retention"].iloc[0],
                      line_dash="dot", line_color=GRID,
                      annotation_text=f"M+1 avg: {avg_ret['avg_retention'].iloc[0]:.1f}%",
                      annotation_font_color=TEXT)
    fig_ret.update_traces(line=dict(width=2.5), marker=dict(size=8))
    fig_ret.update_layout(**PLOTLY_LAYOUT, height=300)
    st.plotly_chart(fig_ret, use_container_width=True)

    col1, col2 = st.columns(2)
    m1_avg = avg_ret["avg_retention"].iloc[0]
    m3_avg = avg_ret[avg_ret["month"] == "M+3"]["avg_retention"].values
    with col1:
        insight(f"📉 <strong>Month 1 retention averages just {m1_avg:.1f}%</strong> — typical for a marketplace "
                "where customers shop by need rather than habit. "
                "Even a 5% lift here would materially increase LTV.")
    with col2:
        insight("💡 <strong>Bright spot:</strong> The 2017-01 cohort (Jan 2017) shows stronger Month 1 "
                "retention than later cohorts — worth investigating what drove that behaviour "
                "(promotional timing, category mix, UX changes).")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 8 — REVENUE FORECASTING
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Revenue Forecasting":
    st.title("🔮 Daily Revenue Forecasting")
    st.markdown(
        "<span style='color:#9ca3af; font-size:0.9rem'>"
        "Deep learning (LSTM/GRU via PyTorch + Darts) vs. a scikit-learn gradient-boosting baseline, "
        "evaluated on a 28-day held-out window · see <code>time_series_forecasting.ipynb</code> for the full pipeline"
        "</span>", unsafe_allow_html=True
    )
    st.markdown("")

    model_labels = {
        "gbr_pred": "GradientBoosting (scikit-learn)",
        "lstm_pred": "LSTM (PyTorch / Darts)",
        "gru_pred": "GRU (PyTorch / Darts)",
    }
    model_colors = {"gbr_pred": TEAL, "lstm_pred": PURPLE, "gru_pred": ORANGE}

    metric_cols = st.columns(len(fc_metrics))
    best_model = min(fc_metrics, key=lambda k: fc_metrics[k]["mape"])
    for col, (name, vals) in zip(metric_cols, fc_metrics.items()):
        col.metric(
            name,
            f"MAPE {vals['mape']:.1f}%",
            f"RMSE R$ {vals['rmse']:,.0f}",
            delta_color="off",
        )

    st.markdown("")
    section("Actual vs. Forecast — Last 28 Days (Held-out Test Window)")
    history_recent = fc_history[fc_history["date"] >= fc_history["date"].max() - pd.Timedelta(days=90)]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=history_recent["date"], y=history_recent["revenue"],
        line=dict(color=GRID, width=1.5), name="History (pre-test)",
    ))
    fig.add_trace(go.Scatter(
        x=fc_results["date"], y=fc_results["actual"],
        line=dict(color=TEXT, width=2.5), mode="lines+markers",
        marker=dict(size=5), name="Actual",
    ))
    for col_name, label in model_labels.items():
        fig.add_trace(go.Scatter(
            x=fc_results["date"], y=fc_results[col_name],
            line=dict(color=model_colors[col_name], width=2, dash="dash"),
            mode="lines+markers", marker=dict(size=4), name=label,
        ))
    fig.update_layout(**PLOTLY_LAYOUT, height=420)
    fig.update_layout(legend=dict(orientation="h", y=1.15, bgcolor="rgba(0,0,0,0)"))
    fig.update_yaxes(title_text="Revenue (R$)", gridcolor=GRID)
    st.plotly_chart(fig, use_container_width=True)

    insight(
        f"📌 <strong>{model_labels[best_model].split(' (')[0]}</strong> had the lowest error on this "
        f"held-out window ({fc_metrics[best_model]['mape']:.1f}% MAPE). On a series this short "
        "(~600 daily points, high day-to-day variance), classical gradient boosting on lag/calendar "
        "features is a genuinely strong baseline — the LSTM/GRU models are architecturally suited to "
        "scaling this to multi-series forecasting (e.g. per-category or per-state revenue) without "
        "re-engineering features per series."
    )

    col1, col2 = st.columns([1, 1])

    with col1:
        section("SHAP Feature Importance (Baseline Model)")
        shap_plot = fc_shap.sort_values("mean_abs_shap")
        fig_shap = px.bar(
            shap_plot, x="mean_abs_shap", y="feature",
            orientation="h",
            labels={"mean_abs_shap": "Mean |SHAP value| (R$)", "feature": ""},
            color="mean_abs_shap",
            color_continuous_scale=[[0, "#2e3250"], [1, TEAL]],
        )
        fig_shap.update_layout(**PLOTLY_LAYOUT, height=360, coloraxis_showscale=False)
        fig_shap.update_traces(marker_line_width=0)
        st.plotly_chart(fig_shap, use_container_width=True)
        insight("🔎 <strong>7-day rolling mean</strong> and <strong>yesterday's revenue</strong> are the "
                "dominant drivers — confirming strong short-term autocorrelation in daily order volume.")

    with col2:
        section("Model Comparison — RMSE & MAPE")
        cmp_df = pd.DataFrame(fc_metrics).T.reset_index().rename(columns={"index": "model"})
        fig_cmp = make_subplots(specs=[[{"secondary_y": True}]])
        fig_cmp.add_trace(
            go.Bar(x=cmp_df["model"], y=cmp_df["rmse"], name="RMSE (R$)",
                   marker_color=INDIGO, opacity=0.85),
            secondary_y=False,
        )
        fig_cmp.add_trace(
            go.Scatter(x=cmp_df["model"], y=cmp_df["mape"], name="MAPE (%)",
                       line=dict(color=ORANGE, width=2.5), mode="lines+markers",
                       marker=dict(size=9)),
            secondary_y=True,
        )
        fig_cmp.update_layout(**PLOTLY_LAYOUT, height=360)
        fig_cmp.update_layout(legend=dict(orientation="h", y=1.15, bgcolor="rgba(0,0,0,0)"))
        fig_cmp.update_yaxes(title_text="RMSE (R$)", secondary_y=False, gridcolor=GRID)
        fig_cmp.update_yaxes(title_text="MAPE (%)", secondary_y=True, gridcolor=GRID, showgrid=False)
        fig_cmp.update_xaxes(tickangle=-15)
        st.plotly_chart(fig_cmp, use_container_width=True)
        insight("⚖️ <strong>Trade-off:</strong> the RNN models trail the baseline on this single series, "
                "but require no manual feature engineering and generalise directly to forecasting "
                "many series in parallel (e.g. one model per product category or state).")

    st.markdown("")
    section("Methodology")
    st.markdown(
        "<div class='insight-box' style='line-height:1.9'>"
        "1. Aggregate order-level data into a daily revenue series (Sept 2016 – Aug 2018, trimmed to the dense window).<br>"
        "2. Hold out the last 28 days as a test set.<br>"
        "3. <strong>Baseline</strong>: scikit-learn <code>GradientBoostingRegressor</code> on lag (1–28 days) and calendar features.<br>"
        "4. <strong>Deep learning</strong>: Darts <code>RNNModel</code> (PyTorch backend) trained as both LSTM and GRU on the scaled series.<br>"
        "5. <strong>Explainability</strong>: SHAP <code>TreeExplainer</code> on the baseline model's feature contributions.<br>"
        "6. Evaluate all three on RMSE and MAPE over the held-out window.<br>"
        "Full code: <code>time_series_forecasting.ipynb</code>."
        "</div>", unsafe_allow_html=True
    )
