# 📊 CSV Analyzer Pro

A production-grade CSV analysis tool with a Streamlit dashboard, automated testing, and AI-powered insights.

---

## What It Does

Upload any CSV file and instantly get:

- **Automatic cleaning** — detects and fixes missing values using 8 strategies
- **Statistical analysis** — descriptive stats for every numeric column
- **4 interactive charts** — distributions, correlation heatmap, categorical bars, missing value comparison
- **AI insights** — skewness detection, high cardinality warnings, multicollinearity alerts
- **Export** — download the cleaned CSV, JSON summary, and stats report

---

## Features

| Feature | Description |
|---|---|
| 8 MV strategies | auto, mean, median, mode, ffill, bfill, drop, none |
| Smart column detection | Automatically classifies numeric vs categorical |
| High-missingness guard | Drops columns with >60% missing values |
| Correlation heatmap | Pearson r matrix with colour coding |
| AI insights | Skewness, cardinality, multicollinearity alerts |
| Export | Cleaned CSV + JSON summary + stats report |
| Dark UI | Polished dark dashboard with custom charts |
| 110+ tests | Full pytest suite with coverage reporting |

---

## Installation

### 1. Clone or download the project

```bash
git clone https://github.com/yourname/csv-analyzer.git
cd csv-analyzer
```

Or just put these files in one folder:
```
csv_analyzer/
├── csv_analyzer.py
├── app.py
├── test_csv_analyzer.py
├── requirements.txt
└── README.md
```

### 2. Create virtual environment

```bash
python -m venv venv
```

### 3. Activate it

```bash
# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Usage

### Run the Dashboard

```bash
streamlit run app.py
```

Opens at `http://localhost:8501` in your browser automatically.

### Run as a Python library

```python
from csv_analyzer import run_pipeline

df, summary = run_pipeline(
    "sales.csv",
    mv_strategy="median",
    plot_dir="./charts",
    summary_json="./summary.json"
)
print(f"{summary['rows_original']} → {summary['rows_after']} rows")
```

### Run from the command line

```bash
python csv_analyzer.py data.csv --mv-strategy median --plot-dir charts
```

Available options:
```
--sep          Column separator (default: ,)
--encoding     File encoding (default: utf-8)
--top          Top N categorical values (default: 5)
--mv-strategy  Missing value strategy (default: auto)
--output       Save summary as JSON
--plot-dir     Output directory for charts
--no-plots     Skip chart generation
--log-level    DEBUG / INFO / WARNING / ERROR
```

---

## Running Tests

```bash
# Run all tests
pytest test_csv_analyzer.py -v

# With coverage report
pytest test_csv_analyzer.py -v --cov=csv_analyzer --cov-report=term-missing

# HTML coverage report (open htmlcov/index.html)
pytest test_csv_analyzer.py --cov=csv_analyzer --cov-report=html
```

Expected result: **110 passed, 2 skipped**

---

## Missing Value Strategies

| Strategy | Description |
|---|---|
| `auto` | Median for numeric, mode for categorical (recommended) |
| `mean` | Arithmetic mean — numeric only |
| `median` | Median value — numeric only |
| `mode` | Most frequent value — all types |
| `ffill` | Forward-fill along row index |
| `bfill` | Backward-fill along row index |
| `drop` | Drop every row containing any NaN |
| `none` | Leave missing values as-is (report only) |

---

## Deploying to Streamlit Cloud (Free)

1. Push your code to a GitHub repository
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app**
4. Select your repo and set **Main file** to `app.py`
5. Click **Deploy** — live in ~2 minutes

---

## Deploying to Render (Free)

1. Push to GitHub
2. Go to [render.com](https://render.com) → New → Web Service
3. Connect your repo
4. Set:
   - **Build command:** `pip install -r requirements.txt`
   - **Start command:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
5. Click **Create Web Service**

---

## Project Structure

```
csv_analyzer/
├── csv_analyzer.py        Core analysis module (stable public API)
├── app.py                 Streamlit dashboard
├── test_csv_analyzer.py   pytest test suite (110+ tests)
├── requirements.txt       Python dependencies
├── pytest.ini             Test configuration
└── README.md              This file
```

---

## License

MIT — free to use, modify, and distribute.
"# csv-analyzer" 
