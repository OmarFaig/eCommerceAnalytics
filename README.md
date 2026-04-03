# 🛒 Olist E-Commerce Customer Intelligence

> **End-to-end analytics portfolio project** — transforming 99k Brazilian e-commerce orders into actionable business intelligence using Python, Pandas, Plotly, and Streamlit.

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.55-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive-3F4F75?logo=plotly&logoColor=white)](https://plotly.com)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Wrangling-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org)

---

## 📸 Dashboard Preview - Streamlit app -> https://ecommerceanalytics-fmxbstdwrxkesvrzmc8u2b.streamlit.app/

The dashboard ships with **7 fully interactive pages**:

| Page | What you'll find |
|------|-----------------|
| 📊 Overview | KPI scorecards + revenue trend + segment distribution + 6 key insights |
| 📈 Revenue & Trends | Monthly revenue/orders, hourly & day-of-week heatmaps, payment mix |
| 📦 Product Categories | Top 15 categories by revenue & AOV, bubble chart |
| 🚚 Delivery Performance | Status breakdown, review scores per status, violin plot, star distribution |
| 🗺️ Geographic Analysis | State-level revenue bar chart, share pie, sortable data table |
| 🎯 RFM Segmentation | Customer scatter map, treemap, segment deep-dive table |
| 🔄 Cohort Analysis | Retention heatmap, average retention curve |

### Revenue & Order Growth
![Revenue Trend](screenshots/01_revenue_trend.png)

### Top Product Categories
![Top Categories](screenshots/02_top_categories.png)

### Delivery Impact on Satisfaction
![Delivery Impact](screenshots/03_delivery_impact.png)

### Geographic Revenue Distribution
![Geographic](screenshots/04_geographic.png)

### RFM Customer Segmentation
![RFM Scatter](screenshots/05_rfm_scatter.png)

### Cohort Retention Analysis
![Cohort Heatmap](screenshots/06_cohort_heatmap.png)

---

## 🗂️ Project Structure

```
eCommerceAnalytics/
│
├── app.py                        # Streamlit dashboard (entry point)
│
├── data/                         # Raw Olist CSV files (not committed — see below)
│   ├── olist_customers_dataset.csv
│   ├── olist_orders_dataset.csv
│   ├── olist_order_items_dataset.csv
│   ├── olist_order_payments_dataset.csv
│   ├── olist_order_reviews_dataset.csv
│   ├── olist_products_dataset.csv
│   ├── olist_sellers_dataset.csv
│   ├── olist_geolocation_dataset.csv
│   └── product_category_name_translation.csv
│
├── processed/                    # Pre-computed Parquet files (output of notebooks)
│   ├── master.parquet            # 99,441 orders — all tables joined + features
│   ├── delivered.parquet         # 96,478 delivered orders only
│   └── rfm.parquet               # 93,358 customers with RFM scores & segments
│
├── data_setup.ipynb              # ETL: load, clean, join, feature engineer
├── eda.ipynb                     # Exploratory data analysis
├── RFM_seg_coh.ipynb             # RFM scoring, segmentation & cohort analysis
│
└── myvenv/                       # Python virtual environment
```

---

## 📊 Dataset

**Source:** [Olist Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (Kaggle)

| Table | Rows | Description |
|-------|------|-------------|
| Orders | 99,441 | Transaction header — timestamps, status, delivery dates |
| Order Items | 112,650 | Line items — products, prices, freight |
| Payments | 103,886 | Payment method and value (multiple per order) |
| Reviews | 99,224 | Customer ratings (1–5 stars) |
| Customers | 99,441 | Demographics — state, city |
| Products | 32,951 | Catalog — categories, dimensions, weight |
| Sellers | 3,095 | Seller information |
| Geolocation | 1,000,163 | Lat/long mapping for CEP codes |

**Coverage:** September 2016 → October 2018 · **R$ 13.6M total revenue** · **96k unique customers**

---

## 🔍 Key Findings

### 1. Delivery Drives Satisfaction — Dramatically
Late deliveries average **1.86 ★** versus **4.31 ★** for early deliveries — a 2.5× gap. With only 4.9% of orders arriving late, logistics improvements have an outsized impact on platform reputation.

### 2. Geographic Concentration Risk
São Paulo + Rio de Janeiro generate **54% of total revenue**. States like Minas Gerais, Bahia, and Paraná are underserved relative to their population — clear expansion targets.

### 3. Low Repeat-Purchase Rate
Month 1 retention averages just **~10%**. Typical of a marketplace (vs. subscription), but even a 5-point improvement would materially lift customer lifetime value.

### 4. Seasonal Spikes Require Surge Capacity
**November 2017 (Black Friday)** was the single strongest month — 3× the average. Q4 logistics planning is critical to avoid late deliveries exactly when acquisition is highest.

### 5. Champions Are Rare and Valuable
Only **7% of customers** qualify as Champions, yet they generate **13% of revenue**. Retention spend on this cohort delivers the highest marginal ROI.

### 6. Optimal Engagement Window
Peak purchasing occurs **Monday–Tuesday at 20:00–21:00 local time**. Email and push campaigns timed to this window will see higher conversion rates.

---

## 🏗️ Technical Approach

### ETL Pipeline (`data_setup.ipynb`)
- Loaded and audited 8 source tables with **1M+ rows**
- Aggregated payments (multi-payment orders → single row)
- Deduplicated reviews (kept most recent per order)
- Engineered 7 analytical features: `delivery_days`, `delivery_delta`, `delivery_status`, `purchase_month/year/dayofweek/hour`, `main_category`
- Persisted to Parquet for fast downstream reads

### Exploratory Data Analysis (`eda.ipynb`)
- Revenue trend analysis with dual-axis monthly view
- Category performance matrix (revenue, volume, AOV)
- Delivery status impact on customer ratings
- State-level geographic breakdown
- Purchase timing patterns (hourly + day-of-week)

### RFM Segmentation & Cohort Analysis (`RFM_seg_coh.ipynb`)
- Scored 93k customers on Recency, Frequency, Monetary (quintile 1–5 scale)
- Classified customers into **8 actionable segments** using RFM thresholds
- Built **23 × 20 cohort retention matrix** with month-over-month retention rates

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- The Olist dataset downloaded from Kaggle into `data/`

### Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/eCommerceAnalytics.git
cd eCommerceAnalytics

# Create and activate virtual environment
python -m venv myvenv
source myvenv/bin/activate        # macOS/Linux
myvenv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

### Run the Notebooks (optional — Parquet files already included)

```bash
jupyter notebook data_setup.ipynb     # Step 1 — ETL
jupyter notebook eda.ipynb            # Step 2 — EDA
jupyter notebook RFM_seg_coh.ipynb    # Step 3 — Segmentation
```

### Launch the Dashboard

```bash
streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 📦 Dependencies

```
pandas
numpy
plotly
streamlit
pyarrow          # Parquet I/O
jupyter
```

---

## 💼 About This Project

This project was built as a **data analytics portfolio piece** to demonstrate:

- **Data Engineering** — joining and cleaning multi-table relational datasets at scale
- **Exploratory Analysis** — deriving business insights from raw transactional data
- **Customer Analytics** — RFM segmentation and cohort retention modelling
- **Data Visualisation** — interactive Plotly charts with a production-quality Streamlit UI
- **Storytelling** — translating analysis into prioritised, actionable business recommendations

---

## 📬 Contact

Feel free to connect or reach out if you have questions about the methodology or want to discuss the findings.

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?logo=linkedin&logoColor=white)](https://linkedin.com/in/YOUR_PROFILE)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-181717?logo=github&logoColor=white)](https://github.com/YOUR_USERNAME)
