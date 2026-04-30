"""
train_model.py
===============

This script trains a simple machine‑learning model on historical price data to
generate buy/sell signals for a Freqtrade strategy.  It expects a CSV file
containing OHLCV data with at least the columns ``date``, ``open``, ``high``,
``low``, ``close`` and ``volume``.  A small synthetic dataset is provided in
``sample_price_data.csv`` for demonstration purposes.

Features are engineered from the price data, including momentum, rolling
volatility and moving‑average deviations.  A binary label is created based on
whether the next day’s return is positive.  A random forest classifier is
trained to predict this label.  After training, the model is saved to
``../models/ai_model.pkl`` for use by the trading strategy.

Usage::

    python train_model.py --input-file path/to/your_price_data.csv

If ``--input-file`` is not provided, the synthetic ``sample_price_data.csv``
will be used.  Optionally specify ``--output-model`` to change where the
trained model is stored.
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute simple technical features from OHLCV data."""
    df = df.copy()
    # Daily returns
    df["return"] = df["close"].pct_change().fillna(0)
    # Momentum: price change over past 5 and 10 days
    df["momentum_5"] = df["close"].pct_change(periods=5).fillna(0)
    df["momentum_10"] = df["close"].pct_change(periods=10).fillna(0)
    # Volatility: rolling std of returns
    df["volatility_5"] = df["return"].rolling(window=5).std().fillna(0)
    df["volatility_10"] = df["return"].rolling(window=10).std().fillna(0)
    # Moving average deviation
    df["ma_5"] = df["close"].rolling(window=5).mean().fillna(df["close"])
    df["ma_10"] = df["close"].rolling(window=10).mean().fillna(df["close"])
    df["price_ma5_diff"] = df["close"] - df["ma_5"]
    df["price_ma10_diff"] = df["close"] - df["ma_10"]
    # Volume rate of change
    df["volume_roc"] = df["volume"].pct_change().fillna(0)
    return df


def prepare_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Prepare features and labels for classification."""
    df = compute_features(df)
    # Target: next day return > 0
    df["future_return"] = df["close"].shift(-1) / df["close"] - 1
    df["label"] = (df["future_return"] > 0).astype(int)
    # Drop the last row (no future return)
    df = df.iloc[:-1]
    feature_cols = [
        "momentum_5",
        "momentum_10",
        "volatility_5",
        "volatility_10",
        "price_ma5_diff",
        "price_ma10_diff",
        "volume_roc",
    ]
    X = df[feature_cols]
    y = df["label"]
    return X, y


def main():
    parser = argparse.ArgumentParser(description="Train AI model for Freqtrade strategy.")
    parser.add_argument(
        "--input-file", type=str, default=None, help="CSV file with OHLCV data."
    )
    parser.add_argument(
        "--output-model",
        type=str,
        default=None,
        help="Path to save the trained model. Default: ../models/ai_model.pkl",
    )
    args = parser.parse_args()

    # Determine paths
    project_root = Path(__file__).resolve().parents[1]
    default_input = project_root / "ai_training" / "sample_price_data.csv"
    input_path = Path(args.input_file) if args.input_file else default_input
    if not input_path.exists():
        raise FileNotFoundError(f"Data file not found: {input_path}")
    df = pd.read_csv(input_path)

    X, y = prepare_dataset(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Model accuracy: {acc:.3f}")

    # Save model
    output_model = Path(args.output_model) if args.output_model else project_root / "models" / "ai_model.pkl"
    output_model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_model)
    print(f"Model saved to {output_model}")


if __name__ == "__main__":
    main()