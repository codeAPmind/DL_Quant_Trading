from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


class LGBMAlphaModel:
    """Qlib + LightGBM multi-factor model."""

    def __init__(self, config: Dict):
        self.config = config
        self.model = None

    def prepare_data(self):
        from qlib.data.dataset import DatasetH
        from qlib.contrib.data.handler import Alpha158

        handler = Alpha158(
            instruments=self.config["data"]["instruments"],
            start_time=self.config["data"]["train_period"][0],
            end_time=self.config["data"]["test_period"][1],
            label=[self.config["data"]["label"]["name"]],
        )
        return DatasetH(
            handler=handler,
            segments={
                "train": self.config["data"]["train_period"],
                "valid": self.config["data"]["valid_period"],
                "test": self.config["data"]["test_period"],
            },
        )

    @staticmethod
    def _to_1d_label(label_frame) -> np.ndarray:
        if hasattr(label_frame, "values"):
            values = label_frame.values
            return values.reshape(-1)
        return np.asarray(label_frame).reshape(-1)

    def train(self, dataset):
        import lightgbm as lgb

        train_data = dataset.prepare("train", col_set=["feature", "label"])
        valid_data = dataset.prepare("valid", col_set=["feature", "label"])
        x_train = train_data["feature"]
        y_train = self._to_1d_label(train_data["label"])
        x_valid = valid_data["feature"]
        y_valid = self._to_1d_label(valid_data["label"])

        dtrain = lgb.Dataset(x_train, label=y_train)
        params = dict(self.config["model"]["params"])
        early_stopping_rounds = params.pop("early_stopping_rounds", 100)
        callbacks = [lgb.log_evaluation(period=50)]

        use_valid = (
            hasattr(x_valid, "shape")
            and x_valid.shape[0] > 0
            and hasattr(x_valid, "ndim")
            and x_valid.ndim == 2
        )
        if use_valid:
            dvalid = lgb.Dataset(x_valid, label=y_valid)
            callbacks.insert(0, lgb.early_stopping(early_stopping_rounds))
            self.model = lgb.train(params, dtrain, valid_sets=[dvalid], callbacks=callbacks)
        else:
            print("[phase1] valid split empty, fallback to train-only LightGBM.")
            self.model = lgb.train(params, dtrain, callbacks=callbacks)
        return self.model

    def predict_scores(self, dataset, segment: str = "test") -> pd.Series:
        if self.model is None:
            raise RuntimeError("Model is not trained.")
        feature_df = dataset.prepare(segment, col_set="feature")
        if feature_df is None or feature_df.empty or getattr(feature_df, "ndim", 0) != 2:
            return pd.Series(dtype=float, name="score")
        preds = self.model.predict(feature_df)
        return pd.Series(preds, index=feature_df.index, name="score")

    def analyze_factors(self, dataset) -> List[Tuple[str, float]]:
        if self.model is None:
            return []
        feature_df = dataset.prepare("train", col_set="feature")
        importance = self.model.feature_importance(importance_type="gain")
        return sorted(
            zip(feature_df.columns.tolist(), importance.tolist()),
            key=lambda x: -x[1],
        )
