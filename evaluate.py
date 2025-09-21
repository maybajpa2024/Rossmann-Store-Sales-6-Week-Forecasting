import argparse, pandas as pd
from sklearn.metrics import mean_absolute_percentage_error

def main(args):
    df = pd.read_csv(args.pred_csv, parse_dates=['Date'])
    truth = pd.read_csv(args.truth_csv, parse_dates=['Date'])
    merged = df.merge(truth[['Store','Date','Sales']], on=['Store','Date'], how='inner')
    mape = mean_absolute_percentage_error(merged['Sales'], merged['PredictedSales'])
    print(f"MAPE: {mape:.4f}")

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred_csv', required=True)
    ap.add_argument('--truth_csv', required=True)
    main(ap.parse_args())
