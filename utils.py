import numpy as np
import pandas as pd

def parse_state_holiday(x):
    # From Rossmann: 0 = none, a = public holiday, b = Easter, c = Christmas
    # Normalize to string labels
    if pd.isna(x):
        return '0'
    x = str(x)
    if x in {'0', 'a', 'b', 'c'}:
        return x
    # Sometimes encoded as 0/1; coerce
    try:
        return '0' if float(x) == 0.0 else 'a'
    except Exception:
        return x

def promo2_active(row):
    # Whether Promo2 is active on a given date
    if row.get('Promo2', 0) != 1:
        return 0
    if pd.isna(row.get('PromoInterval')):
        return 0
    month_name = row['Date'].month_name().strip()
    intervals = [m.strip() for m in str(row['PromoInterval']).split(',')]
    return int(month_name[:3] in [m[:3] for m in intervals])
