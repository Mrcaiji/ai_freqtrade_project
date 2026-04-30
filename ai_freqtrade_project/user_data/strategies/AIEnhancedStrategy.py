"""
AIEnhancedStrategy
==================

This strategy extends the basic Freqtrade strategy by integrating a simple
machine‑learning model to generate dynamic entry/exit signals.  It loads a
pre‑trained model (a random forest classifier) from ``models/ai_model.pkl``
and uses features derived from the price history to predict whether the next
period’s return will be positive.  If the predicted probability exceeds a
configured threshold, the strategy signals a long entry; otherwise it
remains out of the market.  Exit signals are generated when the predicted
probability drops below another threshold.

The features used here mirror those in ``ai_training/train_model.py``.

**Modifications compared to the Freqtrade example strategy:**

* **AI model integration** – Instead of using static indicators or the built‑in
  FreqAI module, this strategy loads a custom model trained offline using
  scikit‑learn.  The model’s predictions directly determine the entry/exit
  conditions.
* **Custom feature engineering** – Features such as momentum, rolling
  volatility, moving‑average deviation and volume rate of change are computed
  on the fly within `populate_indicators` and passed to the model.
* **Simplified configuration** – No FreqAI configuration is required in the
  `config_ai.json` since the AI logic is encapsulated entirely within the
  strategy.  Users only need to ensure the model file exists at
  ``models/ai_model.pkl``.

This file should reside in ``user_data/strategies`` so that Freqtrade can load
it via the `--strategy AIEnhancedStrategy` command‑line option.

"""

import logging
from functools import reduce
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from pandas import DataFrame
from freqtrade.strategy import IStrategy

logger = logging.getLogger(__name__)


class AIEnhancedStrategy(IStrategy):
    # Strategy parameters
    timeframe = "5m"
    startup_candle_count: int = 30
    can_short = False  # Long only
    minimal_roi = {"0": 0.02}
    stoploss = -0.05
    use_exit_signal = True

    # Thresholds for model prediction
    entry_threshold: float = 0.55
    exit_threshold: float = 0.50

    def custom_init(self) -> None:
        """Load the trained ML model at startup."""
        model_path = Path(__file__).resolve().parents[2] / "models" / "ai_model.pkl"
        if not model_path.exists():
            logger.error(
                f"Model file not found at {model_path}. Please train the model via ai_training/train_model.py."
            )
            self.model = None
        else:
            self.model = joblib.load(model_path)
            logger.info(f"Loaded AI model from {model_path}")

    def populate_indicators(self, dataframe: DataFrame, metadata: Dict) -> DataFrame:
        """Create custom features used by the AI model."""
        # Basic safeguards
        if dataframe.empty:
            return dataframe
        # Compute returns
        dataframe["return"] = dataframe["close"].pct_change().fillna(0)
        # Momentum
        dataframe["momentum_5"] = dataframe["close"].pct_change(periods=5).fillna(0)
        dataframe["momentum_10"] = dataframe["close"].pct_change(periods=10).fillna(0)
        # Volatility
        dataframe["volatility_5"] = dataframe["return"].rolling(window=5).std().fillna(0)
        dataframe["volatility_10"] = dataframe["return"].rolling(window=10).std().fillna(0)
        # Moving average deviation
        dataframe["ma_5"] = dataframe["close"].rolling(window=5).mean().fillna(dataframe["close"])
        dataframe["ma_10"] = dataframe["close"].rolling(window=10).mean().fillna(dataframe["close"])
        dataframe["price_ma5_diff"] = dataframe["close"] - dataframe["ma_5"]
        dataframe["price_ma10_diff"] = dataframe["close"] - dataframe["ma_10"]
        # Volume rate of change
        dataframe["volume_roc"] = dataframe["volume"].pct_change().fillna(0)
        return dataframe

    def _model_predict(self, dataframe: DataFrame) -> np.ndarray:
        """Run the ML model on the most recent candles to get prediction probabilities."""
        if self.model is None:
            # If model not available, return zeros (no entries)
            return np.zeros(len(dataframe))
        # Prepare the feature dataframe matching the model's training columns
        feature_cols = [
            "momentum_5",
            "momentum_10",
            "volatility_5",
            "volatility_10",
            "price_ma5_diff",
            "price_ma10_diff",
            "volume_roc",
        ]
        feature_df = dataframe[feature_cols].copy().fillna(0)
        # Use predict_proba if available, else predict
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(feature_df)[:, 1]
        else:
            preds = self.model.predict(feature_df)
            probs = preds.astype(float)
        return probs

    def populate_entry_trend(self, dataframe: DataFrame, metadata: Dict) -> DataFrame:
        """Generate entry signals based on AI model predictions."""
        # Get probability predictions for all rows
        probs = self._model_predict(dataframe)
        dataframe["ai_prob"] = probs
        # Long entry when probability exceeds threshold
        dataframe.loc[
            (dataframe["ai_prob"] > self.entry_threshold), "enter_long"
        ] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: Dict) -> DataFrame:
        """Generate exit signals when predicted probability drops below exit threshold."""
        # Ensure ai_prob exists (compute if needed)
        if "ai_prob" not in dataframe.columns:
            dataframe["ai_prob"] = self._model_predict(dataframe)
        dataframe.loc[
            (dataframe["ai_prob"] < self.exit_threshold), "exit_long"
        ] = 1
        return dataframe