# Customer Personality Marketing ML

![Project Header](assets/Project%20Header.jpg)

Customer segmentation for marketing teams: K-means clustering with PCA, a
reproducible training notebook, and a five-tab Streamlit app that scores new
customers with the exact pipeline that produced the segments.

## Project Overview

The company was sending the same campaign to every customer. This project groups
customers by demographics, spending, browsing, campaign history, and conversion
behaviour, then turns the resulting segments into different marketing actions.

The notebook is the training and analysis record. It writes one deployable
artifact bundle; the app only loads and applies it. Training and scoring cannot
drift apart because both import the same schema, feature formulas, and
preprocessing helpers.

## Key Results

- **Segments**: 4 K-means clusters on 1,861 customers after IQR filtering
  (from 2,240 raw rows)
- **Pipeline**: 35 encoded features → PCA retaining 85% variance
  (10 components, 87.8% cumulative) → K-means (k=4)
- **Quality**: silhouette 0.164, Calinski-Harabasz 467.6, Davies-Bouldin 1.918;
  modest separation is normal for mixed behavioural data and is reported honestly
- **Segment mix**:
  - Premium Engaged Customers — 27.19%
  - High-Browse Low-Convert — 27.67%
  - Mid-Tier Active Customers — 28.26%
  - Low-Engagement Customers — 16.87%

| Segment | Profile | Action |
| --- | --- | --- |
| Premium Engaged | Highest income, spending, campaign acceptance, and CVR; fewest web visits | Protect and upsell; loyalty offers, early access |
| High-Browse Low-Convert | Most web visits, low income, low CVR | Remove friction; entry products and retargeting |
| Mid-Tier Active | Largest group, balanced behaviour, moderate CVR | Upgrade path; bundles and cross-sell |
| Low-Engagement | Smallest group, low across the board | Re-engagement test or reassess fit |

## Project Structure

```
├── .streamlit/
│   └── config.toml              # Light/dark theme
├── assets/                      # Project images and media
├── data/
│   ├── marketing_campaign_data.csv   # Raw source data
│   ├── customer_segments.csv         # Scored training base (generated)
│   ├── cluster_profile.csv           # Segment profile table (generated)
│   ├── cluster_selection_metrics.csv # k-selection metrics (generated)
│   ├── pca_variance.csv              # PCA explained variance (generated)
│   └── batch_example.csv             # Upload template (generated)
├── models/
│   ├── segmentation_pipeline.joblib  # Deployable bundle (generated)
│   ├── kmeans_model.joblib           # Standalone model (generated)
│   └── scalers.joblib                # Standalone scalers (generated)
├── reports/
│   └── eda_report.html               # Automated EDA report (generated)
├── segmentation/                # App package
│   ├── config.py                # Filesystem paths
│   ├── schema.py                # Column lists, thresholds, scaling config
│   ├── features.py              # Shared feature engineering formulas
│   ├── pipeline.py              # Artifact loading and scoring
│   ├── analytics.py             # Segment tables, profiles, quality metrics
│   ├── ui.py                    # Altair charts and formatting
│   └── views/                   # Overview, Predict, Batch, Insights, About
├── tasks/                       # Original bootcamp assignment materials
├── utils/                       # Reusable preprocessing, EDA, clustering helpers
├── main.py                      # Streamlit entry point
├── notebook.ipynb               # EDA, training, and artifact generation
├── pyproject.toml               # Project dependencies (uv/pip)
├── requirements.txt             # Pip-compatible dependencies
└── README.md                    # Project documentation
```

## Quick Start

### Prerequisites

- Python 3.14+
- uv (recommended) or pip

### Installation

```bash
git clone https://github.com/mcikalmerdeka/customer-personality-marketing-ml.git
cd customer-personality-marketing-ml

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
# or
uv sync
```

### Train and Run

Run `notebook.ipynb` from the project root first. It creates the model bundle
and the reference tables the app reads:

```bash
jupyter notebook notebook.ipynb   # Run all cells
streamlit run main.py
```

If the artifacts are missing, the app stops with a message telling you to run the
notebook. Access the app at `http://localhost:8501`.

## App Features

- **Overview** — segment sizes, profile heatmap, PCA scatter, income–spending
  map, spending mix, and correlation matrix.
- **Predict** — score one customer from a form, pre-filled with population
  medians or the median profile of a chosen segment; see the assigned segment,
  metric comparison, and product mix.
- **Batch** — upload a raw CSV in the source format (or use the bundled example),
  score every row, review the distribution, and download the results.
- **Insights** — cluster-selection metrics, explained variance, and segment
  narrative for analysts.
- **About** — model card, pipeline steps, data dictionary, limitations, and
  author links.

The light and dark themes are defined in `.streamlit/config.toml` and follow the
reference layout used by the rest of the portfolio.

## Technical Stack

- Python 3.14
- scikit-learn (K-means, PCA, scalers, encoders)
- pandas, numpy (data processing)
- matplotlib, seaborn (notebook visualisation)
- Altair, Streamlit (interactive app)
- joblib (artifact serialisation)
- uv (dependency management)

## Business Problem

A product-selling company needed to improve campaign effectiveness and stop
wasting budget on one-size-fits-all messaging. The solution segments customers by
demographics, purchasing behaviour, and campaign responsiveness so Marketing can
choose the offer and channel per segment, and Sales can personalise the
conversation.

### Problem Statements

1. **Customer Segmentation** — how can customers be grouped into meaningful
   segments from their characteristics and behaviour?
2. **Campaign Optimization** — how should messaging, offers, and channels differ
   by segment to improve response and conversion?

### Assumptions & Scope

- The historical data is representative of the customer base.
- Past purchases, browsing, and campaign responses are indicative of future
  behaviour.
- Demographic factors (age, education, marital status) influence purchasing.
- Complaints and recency carry information about the customer relationship.
- Segmentation is descriptive: it finds structure, not causal campaign lift.
  Offers still need controlled experiments.

## Deployment

The app is artifact-driven, so the same bundle can run locally or on Streamlit
Community Cloud. Deploy `main.py` together with `segmentation/`, `utils/`,
`models/segmentation_pipeline.joblib`, and the generated files in `data/`.

The previously deployed demo reflects the older release and will not match the
current segment names or layout until it is redeployed.

## Project Background

This project started as a data science bootcamp assignment. The `tasks` folder
contains the original instructions, presentations, and deliverables. The
implementation has since been rebuilt around reusable `utils/` modules, a shared
schema, and a tested scoring pipeline.

## Author

**Muhammad Cikal Merdeka** | Data Analyst/Data Scientist

- [GitHub](https://github.com/mcikalmerdeka)
- [LinkedIn](https://www.linkedin.com/in/mcikalmerdeka)
