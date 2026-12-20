
"""Deterministic basket-level train/validation/test split."""

import json
import logging
from pathlib import Path

import polars as pl

logger = logging.getLogger(__name__)

SPLIT_RATIOS = {
    "train": 0.8,
    "validation": 0.1,
    "test": 0.1,
}

HASH_MULTIPLIER = 2_654_435_761
HASH_MODULUS = 10_000


def build_split_pipeline(
    interactions_path: Path | str,
    seed: int = 42,
) -> pl.LazyFrame:
    """Assign every basket to exactly one deterministic split."""
    if seed < 0:
        raise ValueError("seed must be non-negative")

    interactions = pl.scan_parquet(interactions_path)

    bucket = (
        pl.col("order_id")
        .cast(pl.UInt64)
        .mul(HASH_MULTIPLIER)
        .add(seed % HASH_MODULUS)
        .mod(HASH_MODULUS)
    )

    return interactions.with_columns(
        pl.when(bucket < 8_000)
        .then(pl.lit("train"))
        .when(bucket < 9_000)
        .then(pl.lit("validation"))
        .otherwise(pl.lit("test"))
        .alias("split")
    )


def run_split(
    interactions_path: Path | str = "data/processed/interactions.parquet",
    output_dir: Path | str = "data/processed/splits",
    seed: int = 42,
) -> dict[str, dict[str, int]]:
    """Create train, validation and test Parquet files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    split_pipeline = build_split_pipeline(
        interactions_path=interactions_path,
        seed=seed,
    )

    statistics = {}

    for split_name in SPLIT_RATIOS:
        output_path = output_dir / f"{split_name}.parquet"

        split_pipeline.filter(
            pl.col("split") == split_name
        ).drop("split").sink_parquet(
            output_path,
            compression="zstd",
            compression_level=3,
        )

        stats = (
            pl.scan_parquet(output_path)
            .select(
                pl.len().alias("rows"),
                pl.col("order_id").n_unique().alias("baskets"),
                pl.col("user_id").n_unique().alias("users"),
            )
            .collect()
            .row(0, named=True)
        )

        statistics[split_name] = {
            key: int(value) for key, value in stats.items()
        }

        logger.info(
            "%s: %d baskets, %d rows, %d users",
            split_name,
            stats["baskets"],
            stats["rows"],
            stats["users"],
        )

    manifest = {
        "seed": seed,
        "ratios": SPLIT_RATIOS,
        "statistics": statistics,
    }

    manifest_path = output_dir / "split_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    logger.info("Split manifest saved to %s", manifest_path)

    return statistics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    run_split()
