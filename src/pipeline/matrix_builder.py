
"""Build and serialize an item-item co-occurrence CSR matrix."""

import json
import logging
import time
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp

logger = logging.getLogger(__name__)


def build_index_mappings(
    df: pl.DataFrame | pl.LazyFrame,
) -> tuple[dict[int, int], dict[int, int]]:
    """Build mappings between product IDs and contiguous matrix indices."""
    if isinstance(df, pl.LazyFrame):
        unique_products = (
            df.select("product_id")
            .unique()
            .sort("product_id")
            .collect()
        )
    else:
        unique_products = (
            df.select("product_id")
            .unique()
            .sort("product_id")
        )

    product_ids = unique_products["product_id"].to_list()

    item_to_idx = {
        int(product_id): index
        for index, product_id in enumerate(product_ids)
    }
    idx_to_item = {
        index: product_id
        for product_id, index in item_to_idx.items()
    }

    return item_to_idx, idx_to_item


def build_cooccurrence_matrix(
    df: pl.DataFrame,
    item_to_idx: dict[int, int],
) -> sp.csr_matrix:
    """Build a symmetric item co-occurrence matrix from basket interactions."""
    if not item_to_idx:
        raise ValueError("Cannot build a matrix without products")

    interactions = (
        df.select(["order_id", "product_id"])
        .unique(subset=["order_id", "product_id"])
    )

    orders = (
        interactions.select("order_id")
        .unique()
        .sort("order_id")
        .with_row_index("order_idx")
    )

    items = pl.DataFrame(
        {
            "product_id": list(item_to_idx.keys()),
            "item_idx": list(item_to_idx.values()),
        },
        schema={
            "product_id": pl.UInt32,
            "item_idx": pl.UInt32,
        },
    )

    indexed = (
        interactions
        .join(orders, on="order_id", how="inner")
        .join(items, on="product_id", how="inner")
    )

    row_indices = indexed["order_idx"].to_numpy()
    col_indices = indexed["item_idx"].to_numpy()
    values = np.ones(len(indexed), dtype=np.float32)

    incidence = sp.csr_matrix(
        (values, (row_indices, col_indices)),
        shape=(len(orders), len(item_to_idx)),
        dtype=np.float32,
    )

    cooccurrence = (incidence.T @ incidence).tocsr()
    cooccurrence.setdiag(0)
    cooccurrence.eliminate_zeros()
    cooccurrence.sort_indices()

    return cooccurrence.astype(np.float32)


def run_matrix_builder(
    interactions_path: Path | str = "data/processed/splits/train.parquet",
    output_matrix_path: Path | str = "data/processed/matrix.npz",
    output_indices_path: Path | str = "data/processed/item_indices.json",
) -> None:
    """Build matrix artifacts using training interactions only."""
    start_time = time.perf_counter()

    input_file = Path(interactions_path)
    matrix_file = Path(output_matrix_path)
    indices_file = Path(output_indices_path)

    if not input_file.exists():
        raise FileNotFoundError(f"Training interactions not found: {input_file}")

    matrix_file.parent.mkdir(parents=True, exist_ok=True)
    indices_file.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Reading training interactions from %s", input_file)

    df = pl.read_parquet(
        input_file,
        columns=["order_id", "product_id"],
    )

    df = df.unique(subset=["order_id", "product_id"])

    logger.info("Building product index mappings")

    item_to_idx, idx_to_item = build_index_mappings(df)

    logger.info(
        "Building co-occurrence matrix for %d products",
        len(item_to_idx),
    )

    matrix = build_cooccurrence_matrix(df, item_to_idx)

    logger.info("Saving matrix to %s", matrix_file)
    sp.save_npz(matrix_file, matrix)

    indices_payload = {
        "item_to_idx": item_to_idx,
        "idx_to_item": {
            str(index): product_id
            for index, product_id in idx_to_item.items()
        },
    }

    logger.info("Saving index mappings to %s", indices_file)

    with indices_file.open("w", encoding="utf-8") as file:
        json.dump(indices_payload, file, ensure_ascii=False)

    elapsed = time.perf_counter() - start_time
    matrix_size_mb = matrix_file.stat().st_size / (1024 * 1024)

    logger.info(
        "Matrix build completed in %.2f s. Shape: %s, "
        "non-zeros: %d, size: %.2f MB",
        elapsed,
        matrix.shape,
        matrix.nnz,
        matrix_size_mb,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_matrix_builder()
