"""Train the LightGBM LambdaRank candidate ranker."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from src.models.ranker import CandidateRanker

LOGGER = logging.getLogger(__name__)

# Must differ from both split.py and ranker_dataset.py split hashes.
TRAIN_VALIDATION_HASH_MULTIPLIER = 3_265_443_577
HASH_MODULUS = 10_000
DEFAULT_INPUT = Path("data/processed/ranker/train.parquet")
DEFAULT_OUTPUT = Path("data/processed/ranker/ranker.txt")


def _load_split(input_path: Path, validation_fraction: float, seed: int):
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
        .select("order_id", "retrieval_score", "basket_size", "label")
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
        .sort("order_id")
        .collect()
    )
    validation = (
        data.filter(pl.col("_split_bucket") >= threshold)
        .drop("_split_bucket")
        .sort("order_id")
        .collect()
    )
    if train.is_empty() or validation.is_empty():
        raise ValueError("Train or validation split is empty")
    return train, validation


def _to_training_arrays(frame: pl.DataFrame):
    """Convert sorted rows to features, labels and query-group sizes."""
    order_ids = frame.get_column("order_id").to_numpy()
    _, group_sizes = np.unique(order_ids, return_counts=True)
    features = pd.DataFrame(
        {
            "retrieval_score": frame.get_column("retrieval_score").cast(pl.Float32).to_numpy(),
            "basket_size": frame.get_column("basket_size").cast(pl.Float32).to_numpy(),
        }
    )
    labels = frame.get_column("label").cast(pl.UInt8).to_numpy()
    if int(group_sizes.sum()) != len(labels):
        raise ValueError("Group sizes do not match the number of labels")
    return features, labels, group_sizes.astype(int).tolist()


def _ndcg_at_k(labels: np.ndarray, scores: np.ndarray, groups: list[int], k: int) -> float:
    """Compute binary NDCG@k for groups with one positive candidate each."""
    values = []
    offset = 0
    for group_size in groups:
        group_labels = labels[offset : offset + group_size]
        group_scores = scores[offset : offset + group_size]
        offset += group_size
        order = np.argsort(-group_scores, kind="stable")
        positive_ranks = np.flatnonzero(group_labels[order] == 1)
        if positive_ranks.size:
            rank = int(positive_ranks[0]) + 1
            values.append(1.0 / np.log2(rank + 1) if rank <= k else 0.0)
    if offset != len(labels):
        raise ValueError("Group sizes do not cover all labels")
    return float(np.mean(values)) if values else 0.0


def train_ranker(
    input_path: Path = DEFAULT_INPUT,
    output_path: Path = DEFAULT_OUTPUT,
    validation_fraction: float = 0.1,
    seed: int = 42,
    n_jobs: int = 8,
    n_estimators: int = 500,
    early_stopping_rounds: int = 50,
) -> dict[str, float | int]:
    """Train, validate and save a LambdaRank model."""
    started = time.perf_counter()
    LOGGER.info("Loading candidate dataset: %s", input_path)
    train_frame, validation_frame = _load_split(input_path, validation_fraction, seed)

    train_baskets = train_frame["order_id"].n_unique()
    validation_baskets = validation_frame["order_id"].n_unique()
    total_baskets = train_baskets + validation_baskets
    LOGGER.info(
        "Rows: train=%s, validation=%s | baskets: train=%s (%.1f%%), validation=%s (%.1f%%)",
        f"{train_frame.height:,}",
        f"{validation_frame.height:,}",
        f"{train_baskets:,}",
        100 * train_baskets / total_baskets,
        f"{validation_baskets:,}",
        100 * validation_baskets / total_baskets,
    )

    train_features, train_labels, train_groups = _to_training_arrays(train_frame)
    validation_features, validation_labels, validation_groups = _to_training_arrays(
        validation_frame
    )
    del train_frame, validation_frame

    ranker = CandidateRanker(
        params={
            "n_estimators": n_estimators,
            "n_jobs": n_jobs,
            "eval_at": [10, 20],
            "verbosity": -1,
        }
    )
    LOGGER.info(
        "Training LambdaRank: %d features, %s train rows, %s validation rows",
        train_features.shape[1],
        f"{len(train_labels):,}",
        f"{len(validation_labels):,}",
    )
    ranker.fit(
        features=train_features,
        labels=train_labels,
        groups=train_groups,
        eval_set=(validation_features, validation_labels, validation_groups),
        early_stopping_rounds=early_stopping_rounds,
        log_period=25,
    )

    LOGGER.info("Scoring validation set...")
    validation_scores = ranker.predict(validation_features)
    ndcg_10 = _ndcg_at_k(validation_labels, validation_scores, validation_groups, 10)
    ndcg_20 = _ndcg_at_k(validation_labels, validation_scores, validation_groups, 20)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ranker.save(output_path)
    elapsed = time.perf_counter() - started
    result = {
        "train_rows": len(train_labels),
        "validation_rows": len(validation_labels),
        "train_groups": len(train_groups),
        "validation_groups": len(validation_groups),
        "ndcg_at_10": ndcg_10,
        "ndcg_at_20": ndcg_20,
        "elapsed_seconds": elapsed,
    }
    LOGGER.info("Validation NDCG@10: %.5f", ndcg_10)
    LOGGER.info("Validation NDCG@20: %.5f", ndcg_20)
    LOGGER.info("Model saved: %s", output_path)
    LOGGER.info("Training finished in %.1f seconds", elapsed)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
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
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        n_jobs=args.n_jobs,
        n_estimators=args.n_estimators,
        early_stopping_rounds=args.early_stopping_rounds,
    )


if __name__ == "__main__":
    main()
