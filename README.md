# A-League Women Quantitative Modeling Pipeline

An end-to-end, walk-forward probability modeling and exchange market calibration system for **Australian A-League Women's football**, built on **7 seasons of historical Betfair Exchange data (2020–21 through 2026–27)**.

This repository implements automated data ingestion, leakage-free backtesting, commission-adjusted evaluation, and a scheduled GitHub Pages reporting pipeline.

---

## System Architecture

```mermaid
flowchart LR
    A["Betfair Exchange Data<br/>(scripts/download_data.py)"] --> B["Cleaning & Validation<br/>(src/data_loader.py)"]
    B --> C["Totals Probability Model<br/>(src/model_totals.py)"]
    B --> D["Moneyline Rating Model<br/>(src/model_moneyline.py)"]
    C --> E["Walk-Forward Backtest<br/>& Proper Scoring Rules"]
    D --> E
    E --> F["Dashboard Builder<br/>(scripts/build_dashboard.py)"]
    F --> G["GitHub Pages<br/>(docs/index.html)"]
```

Automated updates run via `.github/workflows/update_dashboard.yml` on manual dispatch and on a weekly schedule (Tuesdays at `06:00 UTC`).

---

## Core Technical Components

### 1. Data Ingestion & Hygiene (`src/data_loader.py`)
- Normalizes multi-season Betfair Exchange market snapshots into structured match-level datasets.
- **Ground-truth settlement:** Resolves outcomes directly from exchange settlement flags (`IS_WINNER`) rather than auxiliary score fields, preventing silent sample drops and selection bias.
- **Leakage prevention:** Excludes in-play and aggregate post-event fields (such as cumulative traded volume) from pre-match feature pipelines.

### 2. Decoupled Probability Engines
- **Totals Model (`src/model_totals.py`):** Parametric goal-count modeling combined with market-implied probabilities and regularized calibration. Evaluates multiple Over/Under goal lines from a unified underlying distribution.
- **Moneyline Model (`src/model_moneyline.py`):** Sequential rating-based (Elo) shrinkage blended with market-implied 1X2 probabilities and calibrated via expanding-window estimation.
- Models are intentionally decoupled to keep error modes independent and evaluate cross-market residual correlation.

### 3. Walk-Forward Evaluation & Statistical Rigor
- **Strictly out-of-sample:** Every prediction is generated using an expanding historical window with zero lookahead into future fixtures or results.
- **Proper scoring rules:** Model updates are accepted only when they improve out-of-sample probability calibration measured by **Log Loss** and **Brier Score** relative to raw market baselines.
- **Commission-aware simulation:** Execution simulation applies full exchange commission (**5% on net winning positions**) rather than gross mid-market pricing.
- **Model selection discipline:** Complexity is only retained when statistically justified via out-of-sample testing (e.g., evaluating overdispersion assumptions with likelihood-ratio tests and pruning candidate features that degrade generalization).
- **Risk diagnostics:** Tracks sample size, t-statistics, drawdown profile, season-over-season stability, and cross-model PnL correlation.

### 4. Automated Reporting (`scripts/build_dashboard.py`)
- Compiles model outputs into `docs/dashboard_data.json` and builds a static, interactive Material-style dashboard at `docs/index.html`.
- Hosted via GitHub Pages (Settings → Pages → Source: **GitHub Actions**).

---

## Repository Structure

```text
.
├── .github/workflows/
│   └── update_dashboard.yml   # Weekly data refresh, modeling, and Pages deploy
├── docs/
│   ├── dashboard_data.json    # Generated reporting payload
│   └── index.html             # Static interactive dashboard
├── scripts/
│   ├── build_dashboard.py     # Aggregates outputs and renders docs/index.html
│   └── download_data.py       # Fetches historical exchange datasets
├── src/
│   ├── data_loader.py         # Parsing, alignment, and leakage-safe preprocessing
│   ├── model_moneyline.py     # Expanding-window Elo & 1X2 calibration engine
│   └── model_totals.py        # Goal-count & totals calibration engine
├── requirements.txt
└── README.md
```

---

## Tech Stack

- **Modeling & Statistics:** Python 3, NumPy, Pandas, SciPy, scikit-learn
- **Data & Automation:** Requests, GitHub Actions
- **Visualization:** HTML/CSS, JavaScript, Chart.js (GitHub Pages)

---

## Running Locally

```bash
pip install -r requirements.txt
python3 scripts/download_data.py

# Run modeling modules (configure parameters via CLI flags; see --help)
python3 -m src.model_totals --help
python3 -m src.model_moneyline --help

# Build static dashboard
python3 scripts/build_dashboard.py
```

Open `docs/index.html` in a browser to view the generated dashboard locally.

---

> **Note:** This README intentionally focuses on system architecture, data hygiene, and validation methodology rather than tuned hyperparameters, snapshot timing rules, or specific market-mispricing findings.
