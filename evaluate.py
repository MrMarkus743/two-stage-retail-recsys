"""Offline evaluation for basket-completion recommendation.

Compares a train-only popularity baseline with the recommender's raw
co-occurrence retrieval. The evaluator deliberately bypasses fallback and
business-rule filtering so retrieval quality can be measured independently.
"""

from __future__ import annotations

import argparse
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
import polars as pl
import scipy.sparse as sp

from src.pipeline.catalog import CatalogRepository
from src.pipeline.recommender import TwoStageRecommender


def leave_one_out_examples(
    basket: list[int],
) -> list[tuple[list[int], int]]:
    """Return one basket-completion example for every product in the basket."""
    if len(basket) < 2:
        raise ValueError("A basket must contain at least two unique products")
    return [
        ([product_id for index, product_id in enumerate(basket) if index != target_index], target)
        for target_index, target in enumerate(basket)
    ]


def compute_ranking_metrics(
    ranked_items: list[int],
    target_items: set[int] | list[int],
    k_list: list[int],
) -> dict[str, float]:
    """Compute multi-relevant-item Recall@K, HitRate@K and NDCG@K."""
    targets = set(target_items)
    if not targets:
        raise ValueError("target_items must not be empty")

    results: dict[str, float] = {}
    for k in k_list:
        top_items = ranked_items[:k]
        hits = sum(item_id in targets for item_id in top_items)
        recall = hits / len(targets)
        hit_rate = float(hits > 0)

        dcg = sum(
            1.0 / math.log2(rank + 2)
            for rank, item_id in enumerate(top_items)
            if item_id in targets
        )
        ideal_hits = min(len(targets), k)
        idcg = sum(1.0 / math.log2(rank + 2) for rank in range(ideal_hits))
        ndcg = dcg / idcg if idcg else 0.0

        results[f"Recall@{k}"] = recall
        results[f"HitRate@{k}"] = hit_rate
        results[f"NDCG@{k}"] = ndcg
    return results


def build_recommender(
    train_baskets: list[list[int]],
) -> tuple[TwoStageRecommender, list[int], dict[int, int], set[int]]:
    """Build the co-occurrence model and popularity statistics from train only."""
    product_frequency = Counter(
        product_id for basket in train_baskets for product_id in set(basket)
    )
    train_products = sorted(product_frequency)
    item_to_idx = {product_id: idx for idx, product_id in enumerate(train_products)}
    idx_to_item = {idx: product_id for product_id, idx in item_to_idx.items()}

    rows: list[int] = []
    cols: list[int] = []
    for row_idx, basket in enumerate(train_baskets):
        for product_id in set(basket):
            rows.append(row_idx)
            cols.append(item_to_idx[product_id])

    incidence = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(len(train_baskets), len(train_products)),
        dtype=np.float32,
    )
    cooccurrence = (incidence.T @ incidence).tocsr()
    cooccurrence.setdiag(0)
    cooccurrence.eliminate_zeros()

    # Stable tie-breaking makes the baseline deterministic.
    top_popular = [
        product_id
        for product_id, _ in sorted(
            product_frequency.items(), key=lambda pair: (-pair[1], pair[0])
        )
    ]

    # Evaluation uses raw retrieval only; metadata is intentionally neutral.
    metadata = {
        product_id: {
            "name": f"Product {product_id}",
            "aisle": "general",
            "department": "general",
        }
        for product_id in train_products
    }
    catalog = CatalogRepository(metadata=metadata, top_popular=top_popular)
    recommender = TwoStageRecommender(
        cooccurrence_matrix=cooccurrence,
        catalog=catalog,
        id_to_idx=item_to_idx,
        idx_to_id=idx_to_item,
    )
    return recommender, top_popular, item_to_idx, set(train_products)


def _evaluate_fold(
    test_baskets: list[tuple[int | str, list[int]]],
    recommender: TwoStageRecommender,
    top_popular: list[int],
    item_to_idx: dict[int, int],
    train_products: set[int],
    k_list: list[int],
    candidate_limit: int,
) -> tuple[dict[str, float], set[int], int, int, int]:
    """Evaluate one fold and return metrics plus coverage diagnostics."""
    accum: dict[str, list[float]] = defaultdict(list)
    retrieved_union: set[int] = set()
    total_targets = 0
    warm_targets = 0
    candidate_count_total = 0
    max_k = max(k_list)

    for _, basket in test_baskets:
        for context, target in leave_one_out_examples(basket):
            total_targets += 1
            is_warm = target in train_products
            warm_targets += int(is_warm)

            valid_indices = [item_to_idx[item] for item in context if item in item_to_idx]
            raw_candidates = (
                recommender._retrieve_candidates(
                    valid_indices=valid_indices,
                    retrieval_limit=candidate_limit,
                )
                if valid_indices
                else []
            )
            candidate_ids = [product_id for product_id, _ in raw_candidates]
            retrieved_union.update(candidate_ids)
            candidate_count_total += len(candidate_ids)

            # The raw retrieval score is the ranking score for the retrieval-only baseline.
            retrieval_ids = candidate_ids[:max_k]
            context_set = set(context)
            popularity_ids = [
                product_id for product_id in top_popular if product_id not in context_set
            ][:max_k]
            target_set = {target}

            accum[f"Retrieval/CandidateRecall@{candidate_limit}"].append(
                float(target in set(candidate_ids))
            )
            if is_warm:
                accum[f"Retrieval/WarmCandidateRecall@{candidate_limit}"].append(
                    float(target in set(candidate_ids))
                )

            for model_name, ranked_ids in (
                ("Retrieval", retrieval_ids),
                ("Popularity", popularity_ids),
            ):
                for metric_name, value in compute_ranking_metrics(
                    ranked_ids, target_set, k_list
                ).items():
                    accum[f"{model_name}/Overall/{metric_name}"].append(value)

                if is_warm:
                    for metric_name, value in compute_ranking_metrics(
                        ranked_ids, target_set, k_list
                    ).items():
                        accum[f"{model_name}/Warm/{metric_name}"].append(value)

    metrics = {name: mean(values) for name, values in accum.items() if values}
    metrics["Diagnostics/TargetTrainCoverage"] = (
        warm_targets / total_targets if total_targets else 0.0
    )
    query_count = total_targets
    metrics["Diagnostics/MeanCandidateCount"] = (
        candidate_count_total / query_count if query_count else 0.0
    )
    metrics["Diagnostics/RetrievalCatalogCoverage"] = (
        len(retrieved_union) / len(train_products) if train_products else 0.0
    )
    return metrics, retrieved_union, total_targets, warm_targets, candidate_count_total


def run_evaluation(
    data_path: Path,
    k_list: list[int] | None = None,
    n_folds: int = 5,
    seed: int = 42,
    candidate_limit: int = 100,
    max_baskets: int | None = None,
) -> dict[str, float]:
    """Run deterministic basket-completion evaluation with train-only artifacts.

    Every product in every test basket is held out once (leave-one-item-out).
    The remaining products form the context. This is more expensive than one
    random target per basket, but removes target-selection randomness and gives
    every product an equal opportunity to be evaluated.
    """
    if k_list is None:
        k_list = [5, 10, 20]
    if not k_list or any(k <= 0 for k in k_list):
        raise ValueError("k_list must contain positive integers")
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")
    if candidate_limit < max(k_list):
        raise ValueError("candidate_limit must be greater than or equal to max(k_list)")
    if max_baskets is not None and max_baskets < n_folds:
        raise ValueError("max_baskets must be at least n_folds")
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    frame = pl.read_parquet(data_path)
    required_columns = {"order_id", "product_id"}
    missing = required_columns - set(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    orders: dict[int | str, list[int]] = defaultdict(list)
    for order_id, product_id in frame.select("order_id", "product_id").iter_rows():
        orders[order_id].append(int(product_id))

    baskets = [
        (order_id, list(dict.fromkeys(products)))
        for order_id, products in orders.items()
        if len(set(products)) >= 2
    ]
    if len(baskets) < n_folds:
        raise ValueError(
            f"Not enough valid baskets ({len(baskets)}) for {n_folds}-fold evaluation"
        )

    rng = random.Random(seed)
    rng.shuffle(baskets)
    if max_baskets is not None:
        baskets = baskets[:max_baskets]
    folds = [baskets[index::n_folds] for index in range(n_folds)]

    fold_metrics: list[dict[str, float]] = []
    total_targets = 0
    warm_targets = 0
    print(
        f"Evaluating {len(baskets):,} baskets | {n_folds} folds | "
        f"leave-one-item-out | candidates={candidate_limit} | "
        f"basket_limit={max_baskets if max_baskets is not None else 'all'}"
    )

    for fold_idx, test_baskets in enumerate(folds):
        train_baskets = [
            basket
            for other_idx, fold in enumerate(folds)
            if other_idx != fold_idx
            for basket in fold
        ]
        recommender, top_popular, item_to_idx, train_products = build_recommender(
            [products for _, products in train_baskets]
        )
        metrics, _, fold_targets, fold_warm_targets, _ = _evaluate_fold(
            test_baskets=test_baskets,
            recommender=recommender,
            top_popular=top_popular,
            item_to_idx=item_to_idx,
            train_products=train_products,
            k_list=k_list,
            candidate_limit=candidate_limit,
        )
        fold_metrics.append(metrics)
        total_targets += fold_targets
        warm_targets += fold_warm_targets
        print(
            f"Fold {fold_idx + 1}/{n_folds}: train={len(train_baskets):,}, "
            f"test={len(test_baskets):,}, "
            f"retrieval NDCG@{max(k_list)}="
            f"{metrics.get(f'Retrieval/Overall/NDCG@{max(k_list)}', 0.0):.4f}, "
            f"popularity NDCG@{max(k_list)}="
            f"{metrics.get(f'Popularity/Overall/NDCG@{max(k_list)}', 0.0):.4f}"
        )

    metric_names = sorted({name for fold in fold_metrics for name in fold})
    results: dict[str, float] = {}
    for name in metric_names:
        values = [fold[name] for fold in fold_metrics if name in fold]
        results[f"{name}/mean"] = mean(values)
        results[f"{name}/fold_std"] = pstdev(values)

    results["Diagnostics/TargetTrainCoverage/overall"] = (
        warm_targets / total_targets if total_targets else 0.0
    )
    results["Diagnostics/TargetUnseenRate/overall"] = (
        1.0 - warm_targets / total_targets if total_targets else 0.0
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/processed/interactions.parquet"),
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--candidate-limit", type=int, default=100)
    parser.add_argument(
        "--max-baskets",
        type=int,
        default=None,
        help="Optional deterministic basket cap for quick development runs; omit for full evaluation.",
    )
    parser.add_argument("--k", type=int, nargs="+", default=[5, 10, 20])
    args = parser.parse_args()

    results = run_evaluation(
        data_path=args.data,
        k_list=args.k,
        n_folds=args.folds,
        seed=args.seed,
        candidate_limit=args.candidate_limit,
        max_baskets=args.max_baskets,
    )
    print("\nOFFLINE BASKET-COMPLETION EVALUATION")
    print("=" * 68)
    for metric, value in sorted(results.items()):
        print(f"{metric:<58} {value:.4f}")
    print("=" * 68)


if __name__ == "__main__":
    main()
