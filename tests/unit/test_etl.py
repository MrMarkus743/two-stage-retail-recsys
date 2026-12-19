"""Unit tests for the Instacart interaction ETL pipeline."""

from pathlib import Path

import polars as pl
import pytest

from src.pipeline.etl import build_interactions_pipeline, run_etl


@pytest.fixture
def synthetic_data(tmp_path: Path) -> tuple[Path, Path]:
    """Create small CSV inputs with valid, undersized and duplicate baskets."""
    products_csv = tmp_path / "order_products.csv"
    orders_csv = tmp_path / "orders.csv"

    products_csv.write_text(
        "order_id,product_id,add_to_cart_order,reordered\n"
        "1,101,1,0\n"
        "1,102,2,1\n"
        "1,103,3,0\n"
        "1,101,4,0\n"
        "2,201,1,0\n"
        "3,101,1,0\n"
        "3,999,2,0\n"
        "4,102,1,0\n"
        "5,103,1,0\n",
        encoding="utf-8",
    )
    orders_csv.write_text(
        "order_id,user_id,order_number\n"
        "1,501,1\n"
        "2,502,1\n"
        "3,501,2\n"
        "4,501,3\n"
        "5,502,2\n",
        encoding="utf-8",
    )
    return products_csv, orders_csv


def test_pipeline_schema_and_deduplication(
    synthetic_data: tuple[Path, Path],
) -> None:
    """Check output dtypes and uniqueness of products within each basket."""
    products_csv, orders_csv = synthetic_data
    result = build_interactions_pipeline(
        products_csv, orders_csv, min_basket_size=1
    ).collect()

    assert result.schema == {
        "order_id": pl.UInt32,
        "user_id": pl.UInt32,
        "product_id": pl.UInt32,
        "add_to_cart_order": pl.UInt8,
        "order_number": pl.UInt8,
        "reordered": pl.UInt8,
    }
    assert result.select(
        pl.struct(["order_id", "product_id"]).n_unique()
    ).item() == result.height
    assert result.filter(
        (pl.col("order_id") == 1) & (pl.col("product_id") == 101)
    ).height == 1


def test_pipeline_filters_undersized_baskets_but_keeps_rare_products(
    synthetic_data: tuple[Path, Path],
) -> None:
    """Keep baskets with at least two items and do not frequency-filter items."""
    products_csv, orders_csv = synthetic_data
    result = build_interactions_pipeline(
        products_csv, orders_csv, min_basket_size=2
    ).collect()

    assert set(result["order_id"].unique().to_list()) == {1, 3}
    assert 999 in result["product_id"].to_list()
    assert result.group_by("order_id").len()["len"].min() >= 2


def test_pipeline_rejects_invalid_minimum_basket_size(
    synthetic_data: tuple[Path, Path],
) -> None:
    """Reject a non-positive minimum basket size."""
    products_csv, orders_csv = synthetic_data
    with pytest.raises(ValueError, match="min_basket_size must be at least 1"):
        build_interactions_pipeline(
            products_csv, orders_csv, min_basket_size=0
        )


def test_run_etl_writes_parquet_and_complete_basket_sample(
    synthetic_data: tuple[Path, Path], tmp_path: Path
) -> None:
    """Write the full dataset and a sample containing whole baskets."""
    products_csv, orders_csv = synthetic_data
    output_path = tmp_path / "processed" / "interactions.parquet"
    sample_path = tmp_path / "sample" / "interactions_sample.parquet"

    run_etl(
        order_products_path=products_csv,
        orders_path=orders_csv,
        output_parquet_path=output_path,
        sample_output_path=sample_path,
        min_basket_size=2,
        sample_baskets=2,
    )

    assert output_path.exists()
    assert sample_path.exists()
    full_data = pl.read_parquet(output_path)
    sample = pl.read_parquet(sample_path)

    assert set(full_data["order_id"].unique().to_list()) == {1, 3}
    assert sample["order_id"].n_unique() == 2
    assert sample.height == full_data.height
    assert sample.schema == full_data.schema

    full_sizes = full_data.group_by("order_id").len().sort("order_id")
    sample_sizes = sample.group_by("order_id").len().sort("order_id")
    assert sample_sizes.equals(full_sizes)


def test_run_etl_can_skip_sample(
    synthetic_data: tuple[Path, Path], tmp_path: Path
) -> None:
    """Allow generating processed Parquet without creating a sample."""
    products_csv, orders_csv = synthetic_data
    output_path = tmp_path / "interactions.parquet"

    run_etl(
        order_products_path=products_csv,
        orders_path=orders_csv,
        output_parquet_path=output_path,
        sample_output_path=None,
        min_basket_size=2,
    )

    assert output_path.exists()
