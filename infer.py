import argparse, joblib, pandas as pd, numpy as np
from pathlib import Path
from src.utils import parse_state_holiday, promo2_active
from src.features.build_features import CATEGORICAL

def build_future_features(future_df: pd.DataFrame, store_df: pd.DataFrame):
    df = future_df.merge(store_df, on='Store', how='left')
    df['StateHoliday'] = df['StateHoliday'].map(parse_state_holiday)

    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Day'] = df['Date'].dt.day
    df['WeekOfYear'] = df['Date'].dt.isocalendar().week.astype(int)
    df['DayOfWeek'] = df['Date'].dt.dayofweek

    comp_open_year = df['CompetitionOpenSinceYear'].fillna(df['Date'].dt.year)
    comp_open_month = df['CompetitionOpenSinceMonth'].fillna(df['Date'].dt.month)
    comp_open_date = pd.to_datetime(dict(year=comp_open_year, month=comp_open_month, day=15))
    df['CompMonthsOpen'] = ((df['Date'] - comp_open_date) / pd.Timedelta(days=30)).clip(lower=0).fillna(0)

    df['Promo2Active'] = df.apply(promo2_active, axis=1)

    for col in ['CompetitionDistance']:
        df[col] = df[col].fillna(df[col].median())

    return df

def main(args):
    art = joblib.load('models/artifacts/model.pkl')
    model = art['model']
    enc = art['encoder']
    feat_cols = art['features']

    # Load store and future calendar
    store = pd.read_csv('data/raw/store.csv')
    future = pd.read_csv(args.future_csv, parse_dates=['Date'])

    # If Open missing, assume open on weekdays
    if 'Open' not in future.columns:
        future['Open'] = (future['Date'].dt.dayofweek < 5).astype(int)
    # default promos/holidays
    for col in ['Promo','SchoolHoliday','StateHoliday']:
        if col not in future.columns:
            future[col] = 0

    # Filter closed
    future = future[future['Open'] == 1].copy()

    X_future = build_future_features(future, store)

    # Encode categoricals
    cat_cols = [c for c in CATEGORICAL if c in X_future.columns]
    X_future[cat_cols] = enc.transform(X_future[cat_cols])

    # Predict
    X_pred = X_future[feat_cols].copy()
    # Replace missing encoded cats
    X_pred[cat_cols] = X_pred[cat_cols].fillna(-1)
    preds = model.predict(X_pred)

    out = future[['Store','Date']].copy()
    out['PredictedSales'] = preds
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    print('Saved forecast to', args.out_csv)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--future_csv', required=True)
    ap.add_argument('--out_csv', default='models/artifacts/forecast_42d.csv')
    main(ap.parse_args())
