"""Train and validate the LightGBM LambdaRank candidate ranker."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from src.models.ranker import CandidateRanker

LOGGER = logging.getLogger(__name__)

TRAIN_VALIDATION_HASH_MULTIPLIER = 3_265_443_577
HASH_MODULUS = 10_000
DEFAULT_INPUT = Path("data/processed/ranker/train.parquet")
DEFAULT_OUTPUT = Path("data/processed/ranker/ranker.txt")
DEFAULT_METRICS = Path("data/processed/metrics/ranker_validation.json")
FEATURE_COLUMNS = ["retrieval_score", "basket_size"]


def _load_split(
    input_path: Path, validation_fraction: float, seed: int
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Load candidates and split complete baskets deterministically."""
    if not input_path.exists():
        raise FileNotFoundError(f"Ranker dataset not found: {input_path}")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    if seed < 0:
        raise ValueError("seed must be non-negative")

    threshold = int((1.0 - validation_fraction) * HASH_MODULUS)
    data = (
        pl.scan_parquet(input_path)
        .select("order_id", "product_id", *FEATURE_COLUMNS, "label")
        .with_columns(
            (
                (
                    pl.col("order_id").cast(pl.UInt64) * TRAIN_VALIDATION_HASH_MULTIPLIER
                    + seed % HASH_MODULUS
                )
                % HASH_MODULUS
            ).alias("_split_bucket")
        )
    )
    train = (
        data.filter(pl.col("_split_bucket") < threshold)
        .drop("_split_bucket")
        .sort(["order_id", "product_id"])
        .collect()
    )
    validation = (
        data.filter(pl.col("_split_bucket") >= threshold)
        .drop("_split_bucket")
        .sort(["order_id", "product_id"])
        .collect()
    )
    if train.is_empty() or validation.is_empty():
        raise ValueError("Train or validation split is empty")
    return train, validation


def _to_training_arrays(
    frame: pl.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray, list[int]]:
    """Convert sorted rows to model features, labels and query-group sizes."""
    order_ids = frame.get_column("order_id").to_numpy()
    _, group_sizes = np.unique(order_ids, return_counts=True)
    features = pd.DataFrame(
        {column: frame.get_column(column).cast(pl.Float32).to_numpy() for column in FEATURE_COLUMNS}
    )
    labels = frame.get_column("label").cast(pl.UInt8).to_numpy()
    groups = group_sizes.astype(int).tolist()
    if sum(groups) != len(labels):
        raise ValueError("Group sizes do not match the number of labels")
    return features, labels, groups


def _group_ranking_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    groups: list[int],
    k_list: tuple[int, ...] = (10, 20),
) -> dict[str, float]:
    """Calculate mean binary/multi-positive ranking metrics over query groups."""
    totals = {f"NDCG@{k}": 0.0 for k in k_list}
    totals.update({f"HitRate@{k}": 0.0 for k in k_list})
    totals.update({f"Recall@{k}": 0.0 for k in k_list})
    offset = 0
    group_count = 0

    for group_size in groups:
        group_labels = labels[offset : offset + group_size]
        group_scores = scores[offset : offset + group_size]
        offset += group_size
        relevant_count = int(np.count_nonzero(group_labels))
        if relevant_count == 0:
            continue

        order = np.argsort(-group_scores, kind="stable")
        ranked_labels = group_labels[order]
        group_count += 1
        for k in k_list:
            top_labels = ranked_labels[:k]
            hits = int(np.count_nonzero(top_labels))
            dcg = float(np.sum(top_labels / np.log2(np.arange(2, len(top_labels) + 2))))
            ideal_count = min(relevant_count, k)
            idcg = float(np.sum(1.0 / np.log2(np.arange(2, ideal_count + 2))))
            totals[f"NDCG@{k}"] += dcg / idcg if idcg else 0.0
            totals[f"HitRate@{k}"] += float(hits > 0)
            totals[f"Recall@{k}"] += hits / relevant_count

    if offset != len(labels):
        raise ValueError("Group sizes do not cover all labels")
    if group_count == 0:
        return {name: 0.0 for name in totals}
    return {name: value / group_count for name, value in totals.items()}


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def train_ranker(
    input_path: Path = DEFAULT_INPUT,
    output_path: Path = DEFAULT_OUTPUT,
    metrics_path: Path = DEFAULT_METRICS,
    validation_fraction: float = 0.1,
    seed: int = 42,
    n_jobs: int = 8,
    n_estimators: int = 500,
    early_stopping_rounds: int = 50,
) -> dict[str, Any]:
    """Train LambdaRank, compare it with retrieval ordering, and save metrics."""
    started = time.perf_counter()
    LOGGER.info("Loading candidate dataset: %s", input_path)
    train_frame, validation_frame = _load_split(input_path, validation_fraction, seed)

    train_features, train_labels, train_groups = _to_training_arrays(train_frame)
    validation_features, validation_labels, validation_groups = _to_training_arrays(
        validation_frame
    )
    LOGGER.info(
        "Rows: train=%s, validation=%s | groups: train=%s, validation=%s",
        f"{len(train_labels):,}",
        f"{len(validation_labels):,}",
        f"{len(train_groups):,}",
        f"{len(validation_groups):,}",
    )

    ranker = CandidateRanker(
        params={
            "n_estimators": n_estimators,
            "n_jobs": n_jobs,
            "metric": "ndcg",
            "eval_at": [10, 20],
            "verbosity": -1,
        }
    )
    LOGGER.info("Training LambdaRank with %d features", train_features.shape[1])
    ranker.fit(
        features=train_features,
        labels=train_labels,
        groups=train_groups,
        eval_set=(validation_features, validation_labels, validation_groups),
        early_stopping_rounds=early_stopping_rounds,
        log_period=25,
    )

    # Compare both orderings on exactly the same validation candidate groups.
    retrieval_scores = validation_features["retrieval_score"].to_numpy(dtype=np.float64)
    ranker_scores = ranker.predict(validation_features)
    retrieval_metrics = _group_ranking_metrics(
        validation_labels, retrieval_scores, validation_groups
    )
    ranker_metrics = _group_ranking_metrics(validation_labels, ranker_scores, validation_groups)

    model = ranker._model
    best_iteration = int(getattr(model, "best_iteration_", 0) or 0)
    tree_count = int(model.booster_.num_trees()) if hasattr(model, "booster_") else 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ranker.save(output_path)
    elapsed = time.perf_counter() - started
    result: dict[str, Any] = {
        "dataset": str(input_path),
        "model": str(output_path),
        "validation_fraction": validation_fraction,
        "seed": seed,
        "train_rows": len(train_labels),
        "validation_rows": len(validation_labels),
        "train_groups": len(train_groups),
        "validation_groups": len(validation_groups),
        "features": FEATURE_COLUMNS,
        "best_iteration": best_iteration,
        "tree_count": tree_count,
        "early_stopping_rounds": early_stopping_rounds,
        "retrieval_baseline": retrieval_metrics,
        "lightgbm": ranker_metrics,
        "elapsed_seconds": round(elapsed, 3),
    }
    _save_json(metrics_path, result)

    for metric in ("NDCG@10", "NDCG@20"):
        LOGGER.info(
            "Validation %s | Retrieval: %.5f | LightGBM: %.5f",
            metric,
            retrieval_metrics[metric],
            ranker_metrics[metric],
        )
    LOGGER.info("Best iteration: %d | trees: %d", best_iteration, tree_count)
    LOGGER.info("Model saved: %s", output_path)
    LOGGER.info("Metrics saved: %s", metrics_path)
    LOGGER.info("Training finished in %.1f seconds", elapsed)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--n-estimators", type=int, default=500)
    parser.add_argument("--early-stopping-rounds", type=int, default=50)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    train_ranker(
        input_path=args.input,
        output_path=args.output,
        metrics_path=args.metrics,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        n_jobs=args.n_jobs,
        n_estimators=args.n_estimators,
        early_stopping_rounds=args.early_stopping_rounds,
    )


if __name__ == "__main__":
    main()
