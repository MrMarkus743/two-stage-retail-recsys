"""Generate leakage-safe training candidates for the learning-to-rank model."""

import logging
import tempfile
import time
from itertools import groupby
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp

from src.pipeline.matrix_builder import (
    build_cooccurrence_matrix,
    build_index_mappings,
)

logger = logging.getLogger(__name__)

HASH_MULTIPLIER = 2_654_435_761
SPLIT_MULTIPLIER = 2_246_822_519
OUTPUT_SCHEMA = {
    "order_id": pl.UInt32,
    "product_id": pl.UInt32,
    "retrieval_score": pl.Float32,
    "basket_size": pl.UInt32,
    "label": pl.UInt8,
}


def _split_baskets(
    interactions: pl.DataFrame,
    seed: int,
    retrieval_fraction: float,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split complete baskets into matrix-building and ranker-example sets."""
    bucket_count = 10_000
    threshold = int(retrieval_fraction * bucket_count)

    keyed = interactions.with_columns(
        (
            (
                pl.col("order_id").cast(pl.UInt64) * SPLIT_MULTIPLIER
                + seed % bucket_count
            )
            % bucket_count
        ).alias("_split_bucket")
    )

    retrieval_fit = keyed.filter(
        pl.col("_split_bucket") < threshold
    ).drop("_split_bucket")
    ranker_examples = keyed.filter(
        pl.col("_split_bucket") >= threshold
    ).drop("_split_bucket")
    return retrieval_fit, ranker_examples


def _target_index(order_id: int, basket_size: int, seed: int) -> int:
    """Choose one basket position deterministically without Python hash()."""
    return (order_id * HASH_MULTIPLIER + seed) % basket_size


def _top_k_from_csr_row(
    indices: np.ndarray,
    scores: np.ndarray,
    product_ids_by_idx: np.ndarray,
    limit: int,
) -> list[tuple[int, float]]:
    """Select exact Top-K from one sparse score row."""
    positive = scores > 0
    indices = indices[positive]
    scores = scores[positive]
    if indices.size == 0:
        return []

    product_ids = product_ids_by_idx[indices]
    take = min(limit, indices.size)

    if indices.size > take:
        boundary = np.partition(scores, indices.size - take)[indices.size - take]
        above = np.flatnonzero(scores > boundary)
        tied = np.flatnonzero(scores == boundary)
        remaining = take - above.size
        if remaining < tied.size:
            tied_choice = np.argpartition(product_ids[tied], remaining - 1)[:remaining]
            selected = np.concatenate((above, tied[tied_choice]))
        else:
            selected = np.concatenate((above, tied))
    else:
        selected = np.arange(indices.size)

    order = np.lexsort((product_ids[selected], -scores[selected]))
    selected = selected[order]
    return [
        (int(product_ids[position]), float(scores[position]))
        for position in selected
    ]


def _retrieve_batch(
    baskets: list[list[int]],
    matrix: sp.csr_matrix,
    item_to_idx: dict[int, int],
    product_ids_by_idx: np.ndarray,
    limit: int,
) -> list[list[tuple[int, float]]]:
    """Retrieve candidates for many baskets with one sparse matrix product."""
    indptr = [0]
    query_indices: list[int] = []
    query_data: list[float] = []
    visible_indices: list[set[int]] = []

    for basket in baskets:
        valid = sorted({item_to_idx[item] for item in basket if item in item_to_idx})
        query_indices.extend(valid)
        query_data.extend([1.0] * len(valid))
        indptr.append(len(query_indices))
        visible_indices.append(set(valid))

    query = sp.csr_matrix(
        (
            np.asarray(query_data, dtype=matrix.dtype),
            np.asarray(query_indices, dtype=np.int32),
            np.asarray(indptr, dtype=np.int64),
        ),
        shape=(len(baskets), matrix.shape[0]),
    )
    score_matrix = (query @ matrix).tocsr()

    results: list[list[tuple[int, float]]] = []
    for row_index, excluded in enumerate(visible_indices):
        start, end = score_matrix.indptr[row_index : row_index + 2]
        row_indices = score_matrix.indices[start:end]
        row_scores = score_matrix.data[start:end]

        if excluded and row_indices.size:
            keep = ~np.isin(row_indices, np.fromiter(excluded, dtype=np.int32))
            row_indices = row_indices[keep]
            row_scores = row_scores[keep]

        results.append(
            _top_k_from_csr_row(
                row_indices,
                row_scores,
                product_ids_by_idx,
                limit,
            )
        )

    return results


def generate_ranker_dataset(
    interactions_path: str | Path = "data/processed/splits/train.parquet",
    output_path: str | Path = "data/processed/ranker/train.parquet",
    candidate_limit: int = 100,
    retrieval_fraction: float = 0.8,
    seed: int = 42,
    basket_batch_size: int = 512,
    output_batch_rows: int = 500_000,
) -> dict[str, int]:
    """Build leakage-safe ranking examples using batched sparse retrieval."""
    if candidate_limit <= 0:
        raise ValueError("candidate_limit must be positive")
    if not 0.0 < retrieval_fraction < 1.0:
        raise ValueError("retrieval_fraction must be between 0 and 1")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    if basket_batch_size <= 0 or output_batch_rows <= 0:
        raise ValueError("Batch sizes must be positive")

    source_path = Path(interactions_path)
    destination = Path(output_path)
    if not source_path.exists():
        raise FileNotFoundError(f"Training interactions not found: {source_path}")
    destination.parent.mkdir(parents=True, exist_ok=True)

    started_at = time.perf_counter()
    logger.info("Reading training interactions from %s", source_path)
    interactions = (
        pl.read_parquet(source_path, columns=["order_id", "product_id"])
        .unique(subset=["order_id", "product_id"])
    )
    retrieval_fit, ranker_examples = _split_baskets(
        interactions, seed=seed, retrieval_fraction=retrieval_fraction
    )

    retrieval_baskets = int(retrieval_fit["order_id"].n_unique())
    ranker_basket_count = int(ranker_examples["order_id"].n_unique())
    logger.info(
        "Split ready: %d source baskets | retrieval: %d | ranker examples: %d",
        interactions["order_id"].n_unique(),
        retrieval_baskets,
        ranker_basket_count,
    )
    if retrieval_fit.is_empty() or ranker_examples.is_empty():
        raise ValueError("Retrieval or ranker-example split is empty")

    matrix_started = time.perf_counter()
    logger.info("Building retrieval matrix from %d baskets", retrieval_baskets)
    item_to_idx, idx_to_item = build_index_mappings(retrieval_fit)
    matrix = build_cooccurrence_matrix(retrieval_fit, item_to_idx).tocsr()
    product_ids_by_idx = np.fromiter(
        (idx_to_item[index] for index in range(matrix.shape[0])),
        dtype=np.int64,
        count=matrix.shape[0],
    )
    logger.info(
        "Retrieval matrix ready: %d products, %d non-zeros, %.1fs",
        matrix.shape[0],
        matrix.nnz,
        time.perf_counter() - matrix_started,
    )

    ranker_examples = ranker_examples.sort(["order_id", "product_id"])
    basket_groups = groupby(
        ranker_examples.iter_rows(),
        key=lambda row: row[0],
    )

    processed_baskets = 0
    positive_groups = 0
    short_baskets = 0
    baskets_seen = 0
    candidate_rows = 0
    output_buffer: list[tuple[int, int, float, int, int]] = []
    part_index = 0
    batch_index = 0
    generation_started = time.perf_counter()

    with tempfile.TemporaryDirectory(
        prefix="ranker_dataset_",
        dir=destination.parent,
    ) as temporary_directory:
        parts_dir = Path(temporary_directory)

        def flush_output() -> None:
            nonlocal output_buffer, part_index
            if not output_buffer:
                return
            part_path = parts_dir / f"part-{part_index:06d}.parquet"
            pl.DataFrame(
                output_buffer,
                schema=OUTPUT_SCHEMA,
                orient="row",
            ).write_parquet(part_path, compression="zstd")
            part_index += 1
            output_buffer = []

        while True:
            batch_started = time.perf_counter()
            batch_baskets: list[tuple[int, list[int], int, int]] = []
            batch_groups_seen = 0

            for _ in range(basket_batch_size):
                try:
                    basket_order_id, basket_rows = next(basket_groups)
                except StopIteration:
                    break

                batch_groups_seen += 1
                basket = [int(row[1]) for row in basket_rows]
                if len(basket) < 2:
                    short_baskets += 1
                    continue

                target_position = _target_index(
                    int(basket_order_id), len(basket), seed
                )
                target_product = basket[target_position]
                visible_basket = basket[:target_position] + basket[target_position + 1 :]
                batch_baskets.append(
                    (
                        int(basket_order_id),
                        visible_basket,
                        target_product,
                        len(visible_basket),
                    )
                )

            if batch_groups_seen == 0:
                break

            baskets_seen += batch_groups_seen
            if batch_baskets:
                candidates_batch = _retrieve_batch(
                    [item[1] for item in batch_baskets],
                    matrix,
                    item_to_idx,
                    product_ids_by_idx,
                    candidate_limit,
                )

                for (order_id, _, target_product, basket_size), candidates in zip(
                    batch_baskets, candidates_batch, strict=True
                ):
                    processed_baskets += 1
                    if not any(
                        product_id == target_product for product_id, _ in candidates
                    ):
                        continue
                    positive_groups += 1
                    for product_id, score in candidates:
                        output_buffer.append(
                            (
                                order_id,
                                product_id,
                                score,
                                basket_size,
                                int(product_id == target_product),
                            )
                        )
                        candidate_rows += 1

            batch_index += 1
            if len(output_buffer) >= output_batch_rows:
                flush_output()

            elapsed = time.perf_counter() - generation_started
            rate = baskets_seen / elapsed if elapsed > 0 else 0.0
            remaining = max(ranker_basket_count - baskets_seen, 0)
            eta = remaining / rate if rate > 0 else 0.0
            recall = positive_groups / processed_baskets if processed_baskets else 0.0
            logger.info(
                "Batch %d | baskets %d/%d (%.1f%%) | positive %d | "
                "candidate recall@%d %.4f | rows %d | %.1f baskets/s | "
                "batch %.1fs | elapsed %.1f min | ETA %.1f min",
                batch_index,
                baskets_seen,
                ranker_basket_count,
                100.0 * baskets_seen / ranker_basket_count,
                positive_groups,
                candidate_limit,
                recall,
                candidate_rows,
                rate,
                time.perf_counter() - batch_started,
                elapsed / 60.0,
                eta / 60.0,
            )

        flush_output()
        if part_index == 0:
            pl.DataFrame(schema=OUTPUT_SCHEMA).write_parquet(
                destination, compression="zstd"
            )
        else:
            pl.scan_parquet(str(parts_dir / "part-*.parquet")).sink_parquet(
                destination, compression="zstd"
            )

    generation_elapsed = time.perf_counter() - generation_started
    total_elapsed = time.perf_counter() - started_at
    statistics = {
        "retrieval_baskets": retrieval_baskets,
        "ranker_baskets": ranker_basket_count,
        "baskets_seen": baskets_seen,
        "processed_baskets": processed_baskets,
        "positive_groups": positive_groups,
        "skipped_groups": processed_baskets - positive_groups,
        "short_baskets": short_baskets,
        "candidate_rows": candidate_rows,
    }
    logger.info(
        "Dataset saved: %s | positive groups %d/%d | candidate recall@%d %.4f | "
        "candidate rows %d | generation %.1f min | total %.1f min",
        destination,
        positive_groups,
        processed_baskets,
        candidate_limit,
        positive_groups / processed_baskets if processed_baskets else 0.0,
        candidate_rows,
        generation_elapsed / 60.0,
        total_elapsed / 60.0,
    )
    return statistics


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    generate_ranker_dataset()
