import argparse, yaml, joblib, os
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_percentage_error
from src.data.make_dataset import load_and_merge
from src.features.build_features import select_features, CATEGORICAL
from sklearn.preprocessing import OrdinalEncoder

def get_model(kind: str, params: dict):
    if kind == 'lightgbm':
        from lightgbm import LGBMRegressor
        return LGBMRegressor(**params)
    elif kind == 'xgboost':
        from xgboost import XGBRegressor
        return XGBRegressor(**params, objective='reg:squarederror')
    else:
        raise ValueError('Unknown model type: %s' % kind)

def main(args):
    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)

    df = load_and_merge()
    X, y = select_features(df)

    # Encode categoricals
    cat_cols = [c for c in CATEGORICAL if c in X.columns]
    enc = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    X[cat_cols] = enc.fit_transform(X[cat_cols])

    # Sort by date for time series split
    if 'Date' in X.columns:
        order = X['Date'].argsort().values
        X = X.iloc[order].reset_index(drop=True)
        y = y.iloc[order].reset_index(drop=True)

    # Remove Date from features for modeling
    feat_cols = [c for c in X.columns if c != 'Date']

    model = get_model(cfg['model']['type'], cfg['model']['params'])

    # Simple time series CV by chronological order
    n_folds = cfg['cv']['n_folds']
    tscv = TimeSeriesSplit(n_splits=n_folds)

    oof = np.zeros(len(X))
    for fold, (tr, va) in enumerate(tscv.split(X)):
        model.fit(X.loc[tr, feat_cols], y.loc[tr])
        pred = model.predict(X.loc[va, feat_cols])
        oof[va] = pred
        mape = mean_absolute_percentage_error(y.loc[va], pred)
        print(f"Fold {fold+1}/{n_folds} MAPE: {mape:.4f}")

    mape_oof = mean_absolute_percentage_error(y, oof)
    print(f"OOF MAPE: {mape_oof:.4f}")

    # Retrain on all
    model.fit(X[feat_cols], y)

    # Save artifacts
    out_dir = Path('models/artifacts')
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({'model': model, 'encoder': enc, 'features': feat_cols}, out_dir/'model.pkl')
    print('Saved model to', out_dir/'model.pkl')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/params.yaml')
    main(p.parse_args())
