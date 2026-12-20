"""Learning-to-rank model for recommendation candidates."""

from collections.abc import Sequence
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


class CandidateRanker:
    """LightGBM LambdaRank model for basket-completion candidates."""

    def __init__(self, params: dict | None = None) -> None:
        self._params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "n_estimators": 300,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 30,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "random_state": 42,
            "n_jobs": -1,
            "verbosity": -1,
        }
        if params:
            self._params.update(params)

        self._model: lgb.LGBMRanker | lgb.Booster | None = None
        self._feature_names: list[str] | None = None

    @staticmethod
    def _validate_groups(
        labels: Sequence[int],
        groups: Sequence[int],
    ) -> None:
        if not groups or any(size <= 0 for size in groups):
            raise ValueError("Every query group must contain at least one candidate")

        if sum(groups) != len(labels):
            raise ValueError("The sum of group sizes must equal the number of labels")

        if not set(labels).issubset({0, 1}):
            raise ValueError("Labels must be binary: 0 or 1")

    @staticmethod
    def _validate_features(features: pd.DataFrame) -> None:
        if features.empty:
            raise ValueError("Feature matrix must not be empty")

        if not features.columns.is_unique:
            raise ValueError("Feature names must be unique")

        if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in features.dtypes):
            raise ValueError("All features must be numeric")

        values = features.to_numpy(dtype=np.float64)
        if np.isinf(values).any():
            raise ValueError("Features must not contain infinite values")

    def fit(
        self,
        features: pd.DataFrame,
        labels: Sequence[int],
        groups: Sequence[int],
        eval_set: tuple[pd.DataFrame, Sequence[int], Sequence[int]] | None = None,
        early_stopping_rounds: int = 50,
        log_period: int = 25,
    ) -> "CandidateRanker":
        """Train the ranker on candidate groups ordered by basket."""
        labels = list(labels)
        groups = list(groups)

        self._validate_features(features)
        self._validate_groups(labels, groups)

        self._feature_names = features.columns.tolist()
        model = lgb.LGBMRanker(**self._params)

        fit_kwargs = {"group": groups}

        if eval_set is not None:
            eval_features, eval_labels, eval_groups = eval_set
            eval_labels = list(eval_labels)
            eval_groups = list(eval_groups)

            self._validate_features(eval_features)
            self._validate_groups(eval_labels, eval_groups)

            if eval_features.columns.tolist() != self._feature_names:
                raise ValueError("Evaluation features must match training features")

            fit_kwargs.update(
                {
                    "eval_set": [(eval_features, eval_labels)],
                    "eval_group": [eval_groups],
                    "callbacks": [
                        lgb.log_evaluation(period=log_period),
                        lgb.early_stopping(
                            stopping_rounds=early_stopping_rounds,
                            verbose=False,
                        ),
                    ],
                }
            )

        model.fit(features, labels, **fit_kwargs)
        self._model = model
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """Return relevance scores for candidates."""
        if self._model is None or self._feature_names is None:
            raise RuntimeError("The ranker has not been trained or loaded")

        self._validate_features(features)

        if features.columns.tolist() != self._feature_names:
            raise ValueError("Prediction features must match training features")

        return np.asarray(self._model.predict(features), dtype=np.float64)

    def rank(self, features: pd.DataFrame) -> np.ndarray:
        """Return row indices sorted by predicted relevance, descending."""
        scores = self.predict(features)
        return np.argsort(-scores, kind="stable")

    def save(self, path: str | Path) -> None:
        """Save the trained LightGBM model."""
        if self._model is None:
            raise RuntimeError("Cannot save an untrained ranker")

        if isinstance(self._model, lgb.LGBMRanker):
            booster = self._model.booster_
            print("Trees before save:", booster.num_trees())
            print("Best iteration:", self._model.best_iteration_)
        else:
            booster = self._model

        booster.save_model(str(path))
        print("Trees after save:", lgb.Booster(model_file=str(path)).num_trees())

    @classmethod
    def load(cls, path: str | Path) -> "CandidateRanker":
        """Load a trained LightGBM model."""
        model = cls()
        model._model = lgb.Booster(model_file=str(path))
        model._feature_names = model._model.feature_name()
        return model
