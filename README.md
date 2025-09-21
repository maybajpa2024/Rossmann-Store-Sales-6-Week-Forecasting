# Rossmann Store Sales – 6‑Week Forecasting

This repository contains a ready-to-run, production-lean baseline for forecasting **daily sales for the next six weeks** across Rossmann stores. It ships with:

- Clean repo structure (data, src, notebooks, tests)
- Baseline feature engineering and LightGBM/XGBoost model
- Time-based cross‑validation grouped by date
- Simple forecasting scaffold for the next 42 days
- CI with GitHub Actions, Dockerfile, and Makefile
- Reproducible `requirements.txt`

> Bring your `train.csv` and `store.csv` into `data/raw/` and you're set.

## Quick start

```bash
# 1) Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 2) Install deps
pip install --upgrade pip
pip install -r requirements.txt

# 3) Put data files (Kaggle Rossmann format) here:
#    data/raw/train.csv
#    data/raw/store.csv

# 4) Train (saves model to models/artifacts/)
make train

# 5) Make a naive 6-week forecast (requires a future calendar)
#    Provide data/external/future_calendar.csv (see template)
make forecast
```

### Repo layout

```
.
├── configs/
│   └── params.yaml
├── data/
│   ├── external/            # future calendar & holidays
│   ├── interim/
│   ├── processed/
│   └── raw/                 # put train.csv and store.csv here
├── models/
│   └── artifacts/
├── notebooks/
│   └── 01_eda.ipynb
├── src/
│   ├── data/
│   │   └── make_dataset.py
│   ├── features/
│   │   └── build_features.py
│   ├── models/
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── infer.py
│   └── utils.py
├── tests/
│   └── test_imports.py
├── .github/workflows/ci.yml
├── .gitignore
├── Dockerfile
├── LICENSE
├── Makefile
├── pyproject.toml
└── requirements.txt
```

## Data

Expected columns (Kaggle Rossmann format):
- `train.csv`: `Store, DayOfWeek, Date, Sales, Customers, Open, Promo, StateHoliday, SchoolHoliday`
- `store.csv`: `Store, StoreType, Assortment, CompetitionDistance, CompetitionOpenSinceMonth, CompetitionOpenSinceYear, Promo2, Promo2SinceWeek, Promo2SinceYear, PromoInterval`

Place both files into `data/raw/` before running training.

## Forecasting

For out-of-sample forecasting, we need a 42‑day future calendar per store (open/closed, promos, holidays). Use the template at `data/external/future_calendar_template.csv` and fill it with your known schedule. Then run:

```bash
python -m src.models.infer   --future_csv data/external/future_calendar.csv   --out_csv models/artifacts/forecast_42d.csv
```

If you don’t have promo/holiday plans, the script will default to `Open=1` and `Promo=0` for all business days and will skip closed days.

## Notes

- Baseline is intentionally simple and pragmatic. Improve feature engineering, holiday calendars, and model tuning for better accuracy.
- The CI checks imports and formatting quickly; expand with real tests as you iterate.

Happy modeling!
