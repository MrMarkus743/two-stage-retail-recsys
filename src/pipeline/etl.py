
"""ETL pipeline for preparing Instacart basket interactions."""

import logging
import time
from pathlib import Path

import polars as pl

logger = logging.getLogger(__name__)

ORDER_PRODUCTS_SCHEMA = {
    "order_id": pl.UInt32,
    "product_id": pl.UInt32,
    "add_to_cart_order": pl.UInt8,
    "reordered": pl.UInt8,
}

ORDERS_SCHEMA = {
    "order_id": pl.UInt32,
    "user_id": pl.UInt32,
    "order_number": pl.UInt8,
}

INTERACTION_COLUMNS = [
    "order_id",
    "user_id",
    "product_id",
    "add_to_cart_order",
    "order_number",
    "reordered",
]


def build_interactions_pipeline(
    order_products_path: str | Path,
    orders_path: str | Path,
    min_basket_size: int = 2,
) -> pl.LazyFrame:
    """Build a lazy pipeline for clean basket interactions."""
    if min_basket_size < 1:
        raise ValueError("min_basket_size must be at least 1")

    products = pl.scan_csv(
        order_products_path,
        schema_overrides=ORDER_PRODUCTS_SCHEMA,
    )

    orders = (
        pl.scan_csv(
            orders_path,
            schema_overrides=ORDERS_SCHEMA,
        )
        .select(["order_id", "user_id", "order_number"])
    )

    interactions = products.join(orders, on="order_id", how="inner")

    interactions = interactions.unique(
        subset=["order_id", "product_id"],
        keep="first",
    )

    if min_basket_size > 1:
        interactions = interactions.filter(
            pl.len().over("order_id") >= min_basket_size
        )

    return interactions.select(INTERACTION_COLUMNS)


def create_basket_sample(
    input_path: Path,
    output_path: Path,
    sample_baskets: int,
    seed: int = 42,
) -> None:
    """Create a deterministic sample containing complete baskets."""
    if sample_baskets < 1:
        raise ValueError("sample_baskets must be positive")

    source = pl.scan_parquet(input_path)

    selected_orders = (
        source.select("order_id")
        .unique()
        .with_columns(
            pl.col("order_id")
            .cast(pl.UInt64)
            .mul(2_654_435_761)
            .add(seed)
            .mod(2**64)
            .alias("_sample_key")
        )
        .sort("_sample_key")
        .limit(sample_baskets)
        .select("order_id")
        .collect()
    )

    sample = source.join(
        selected_orders.lazy(),
        on="order_id",
        how="inner",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sample.sink_parquet(output_path, compression="zstd")

    logger.info(
        "Created basket sample: %s (%d baskets)",
        output_path,
        len(selected_orders),
    )


def run_etl(
    order_products_path: Path | str,
    orders_path: Path | str,
    output_parquet_path: Path | str = "data/processed/interactions.parquet",
    sample_output_path: Path | str | None = "data/sample/interactions_sample.parquet",
    min_basket_size: int = 2,
    sample_baskets: int = 100,
) -> None:
    """Prepare interactions and optionally create a basket-level sample."""
    start_time = time.perf_counter()

    output_file = Path(output_parquet_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Building interaction pipeline")

    pipeline = build_interactions_pipeline(
        order_products_path=order_products_path,
        orders_path=orders_path,
        min_basket_size=min_basket_size,
    )

    logger.info("Writing interactions to %s", output_file)

    pipeline.sink_parquet(
        output_file,
        compression="zstd",
        compression_level=3,
        row_group_size=100_000,
    )

    file_size_mb = output_file.stat().st_size / (1024 * 1024)
    elapsed = time.perf_counter() - start_time

    logger.info(
        "ETL completed in %.2f s. File size: %.2f MB",
        elapsed,
        file_size_mb,
    )

    if sample_output_path:
        create_basket_sample(
            input_path=output_file,
            output_path=Path(sample_output_path),
            sample_baskets=sample_baskets,
        )


if __name__ == "__main__":
    run_etl(
        order_products_path="data/raw/order_products__prior.csv",
        orders_path="data/raw/orders.csv",
    )
