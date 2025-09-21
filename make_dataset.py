import pandas as pd
from pathlib import Path
from src.utils import parse_state_holiday, promo2_active

def load_and_merge(raw_dir='data/raw', save_interim='data/interim/merged.parquet'):
    raw = Path(raw_dir)
    train = pd.read_csv(raw/'train.csv', parse_dates=['Date'])
    store = pd.read_csv(raw/'store.csv')
    df = train.merge(store, on='Store', how='left')

    # Basic cleaning
    df['StateHoliday'] = df['StateHoliday'].map(parse_state_holiday)
    # Filter closed days and zero sales
    df = df[(df['Open'] == 1) & (df['Sales'] > 0)]

    # Date parts
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Day'] = df['Date'].dt.day
    df['WeekOfYear'] = df['Date'].dt.isocalendar().week.astype(int)
    df['DayOfWeek'] = df['Date'].dt.dayofweek

    # Competition open time in months since opening
    comp_open_year = df['CompetitionOpenSinceYear'].fillna(df['Date'].dt.year)
    comp_open_month = df['CompetitionOpenSinceMonth'].fillna(df['Date'].dt.month)
    comp_open_date = pd.to_datetime(dict(year=comp_open_year, month=comp_open_month, day=15))
    df['CompMonthsOpen'] = ((df['Date'] - comp_open_date) / pd.Timedelta(days=30)).clip(lower=0).fillna(0)

    # Promo2 active
    df['Promo2Active'] = df.apply(promo2_active, axis=1)

    # Fill numeric na
    for col in ['CompetitionDistance']:
        df[col] = df[col].fillna(df[col].median())

    if save_interim:
        Path(save_interim).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(save_interim, index=False)

    return df
