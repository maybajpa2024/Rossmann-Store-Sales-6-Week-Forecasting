import pandas as pd

CATEGORICAL = ['StoreType', 'Assortment', 'StateHoliday']
DROP_COLS = ['Customers', 'Open']

def select_features(df: pd.DataFrame):
    target = 'Sales'
    features = [c for c in df.columns if c not in {target} | set(DROP_COLS)]
    return df[features], df[target]
