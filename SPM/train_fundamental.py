from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import numpy as np
from data.sectors import ALL_TICKERS
from models.fundamental import (
    build_fundamental_dataset,
    train_fundamental_model,
    save_fundamental_model,
    _fund_dir,
)

def main(tickers, force_rebuild):
    print(f"\n{'#'*55}")
    print(f"  FUNDAMENTAL MODEL TRAINING")
    print(f"  Tickers : {len(tickers)}")
    print(f"{'#'*55}\n")
    df = build_fundamental_dataset(tickers, force_rebuild=force_rebuild)
    model, scaler, oof_proba, oof_labels = train_fundamental_model(df)
    save_fundamental_model(model, scaler, df)
    np.save(_fund_dir() / "fund_oof_proba.npy",  oof_proba)
    np.save(_fund_dir() / "fund_oof_labels.npy", oof_labels)
    print(f"\n[Done] Saved to {_fund_dir()}/")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers",       nargs="+", default=None)
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args()
    main(args.tickers or ALL_TICKERS, args.force_rebuild)
