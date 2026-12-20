"""Evaluate trained retrieval and ranking artifacts on the held-out test split.

Reports candidate recall and compares raw co-occurrence order, LightGBM order,
and a train-only popularity baseline on identical leave-one-item-out queries.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import polars as pl

from src.models.ranker import CandidateRanker
from src.models.retrieval import CandidateRetriever

LOGGER = logging.getLogger(__name__)

DEFAULT_DATA = Path("data/processed/splits/test.parquet")
DEFAULT_MATRIX = Path("data/processed/matrix.npz")
DEFAULT_INDICES = Path("data/processed/item_indices.json")
DEFAULT_RANKER = Path("data/processed/ranker/ranker.txt")
DEFAULT_POPULAR = Path("data/processed/top_popular.json")
DEFAULT_OUTPUT = Path("data/processed/metrics/test_evaluation.json")


def _load_baskets(path: Path) -> list[tuple[int, list[int]]]:
    if not path.exists():
        raise FileNotFoundError(f"Test interactions not found: {path}")
    frame = pl.read_parquet(path, columns=["order_id", "product_id"])
    baskets: dict[int, list[int]] = defaultdict(list)
    for order_id, product_id in frame.iter_rows():
        baskets[int(order_id)].append(int(product_id))
    return [
        (order_id, list(dict.fromkeys(items)))
        for order_id, items in baskets.items()
        if len(set(items)) >= 2
    ]


def _ranking_metrics(ranked_ids: list[int], target: int, k_list: list[int]) -> dict[str, float]:
    try:
        rank = ranked_ids.index(target) + 1
    except ValueError:
        rank = None
    result: dict[str, float] = {}
    for k in k_list:
        hit = rank is not None and rank <= k
        result[f"HitRate@{k}"] = float(hit)
        result[f"Recall@{k}"] = float(hit)  # one held-out target per query
        result[f"NDCG@{k}"] = 1.0 / math.log2(rank + 1) if hit and rank else 0.0
    return result


def _accumulate(
    totals: dict[str, float],
    prefix: str,
    ranked_ids: list[int],
    target: int,
    k_list: list[int],
) -> None:
    for name, value in _ranking_metrics(ranked_ids, target, k_list).items():
        totals[f"{prefix}/{name}"] += value


def run_evaluation(
    data_path: Path = DEFAULT_DATA,
    matrix_path: Path = DEFAULT_MATRIX,
    indices_path: Path = DEFAULT_INDICES,
    ranker_path: Path = DEFAULT_RANKER,
    popular_path: Path = DEFAULT_POPULAR,
    output_path: Path = DEFAULT_OUTPUT,
    k_list: list[int] | None = None,
    candidate_limit: int = 100,
    max_baskets: int | None = 5_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate all three ranking strategies on identical held-out queries."""
    started = time.perf_counter()
    k_list = k_list or [5, 10, 20]
    if not k_list or any(k <= 0 for k in k_list):
        raise ValueError("k_list must contain positive integers")
    if candidate_limit < max(k_list):
        raise ValueError("candidate_limit must be >= max(k_list)")
    if max_baskets is not None and max_baskets <= 0:
        max_baskets = None

    for path in (matrix_path, indices_path, ranker_path, popular_path):
        if not path.exists():
            raise FileNotFoundError(f"Required evaluation artifact not found: {path}")

    baskets = _load_baskets(data_path)
    if not baskets:
        raise ValueError("No test baskets with at least two unique products")
    rng = random.Random(seed)
    rng.shuffle(baskets)
    if max_baskets is not None:
        baskets = baskets[:max_baskets]

    retriever = CandidateRetriever.from_artifacts(matrix_path, indices_path)
    ranker = CandidateRanker.load(ranker_path)
    popular_payload = json.loads(popular_path.read_text(encoding="utf-8"))
    if not isinstance(popular_payload, dict) or "top_popular" not in popular_payload:
        raise ValueError("Popularity artifact must contain 'top_popular'")
    top_popular = [int(item) for item in popular_payload["top_popular"]]
    train_products = set(retriever._item_to_idx)

    totals: dict[str, float] = defaultdict(float)
    total_queries = 0
    warm_queries = 0
    candidate_hits = 0
    candidate_total = 0

    LOGGER.info(
        "Evaluating %d baskets | leave-one-item-out | candidate_limit=%d",
        len(baskets),
        candidate_limit,
    )
    for basket_index, (_, basket) in enumerate(baskets, start=1):
        for target in basket:
            context = [item for item in basket if item != target]
            candidates = retriever.retrieve(context, limit=candidate_limit)
            candidate_ids = [item_id for item_id, _ in candidates]
            candidate_set = set(candidate_ids)
            is_warm = target in train_products

            total_queries += 1
            warm_queries += int(is_warm)
            candidate_total += len(candidates)
            candidate_hits += int(target in candidate_set)
            totals["Retrieval/CandidateRecall"] += float(target in candidate_set)

            _accumulate(totals, "Retrieval", candidate_ids, target, k_list)

            if candidates:
                features = pd.DataFrame(
                    {
                        "retrieval_score": [score for _, score in candidates],
                        "basket_size": [len(set(context))] * len(candidates),
                    },
                    columns=["retrieval_score", "basket_size"],
                )
                model_scores = ranker.predict(features)
                ranked_indices = sorted(
                    range(len(candidates)),
                    key=lambda index: (-float(model_scores[index]), candidates[index][0]),
                )
                ranker_ids = [candidates[index][0] for index in ranked_indices]
            else:
                ranker_ids = []
            _accumulate(totals, "LightGBM", ranker_ids, target, k_list)

            popularity_ids = [item for item in top_popular if item not in set(context)][
                : max(k_list)
            ]
            _accumulate(totals, "Popularity", popularity_ids, target, k_list)

            if is_warm:
                totals["Diagnostics/WarmCandidateRecall"] += float(target in candidate_set)
                _accumulate(totals, "Warm/Retrieval", candidate_ids, target, k_list)
                _accumulate(totals, "Warm/LightGBM", ranker_ids, target, k_list)
                _accumulate(totals, "Warm/Popularity", popularity_ids, target, k_list)

        if basket_index % 500 == 0:
            LOGGER.info("Processed %d/%d test baskets", basket_index, len(baskets))

    if total_queries == 0:
        raise ValueError("No evaluation queries were generated")

    results: dict[str, Any] = {
        "data": str(data_path),
        "matrix": str(matrix_path),
        "ranker": str(ranker_path),
        "seed": seed,
        "baskets_evaluated": len(baskets),
        "queries_evaluated": total_queries,
        "warm_queries": warm_queries,
        "cold_queries": total_queries - warm_queries,
        "candidate_limit": candidate_limit,
        "mean_candidate_count": candidate_total / total_queries,
        "candidate_recall": candidate_hits / total_queries,
        "warm_candidate_recall": (
            totals["Diagnostics/WarmCandidateRecall"] / warm_queries if warm_queries else 0.0
        ),
        "metrics": {
            name: value / total_queries
            for name, value in totals.items()
            if not name.startswith("Warm/") and not name.startswith("Diagnostics/")
        },
        "warm_metrics": {
            name.removeprefix("Warm/"): value / warm_queries
            for name, value in totals.items()
            if name.startswith("Warm/") and warm_queries
        },
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    LOGGER.info("Candidate Recall@%d: %.5f", candidate_limit, results["candidate_recall"])
    for model_name in ("Retrieval", "LightGBM", "Popularity"):
        for k in k_list:
            metric = f"{model_name}/NDCG@{k}"
            LOGGER.info("%s: %.5f", metric, results["metrics"].get(metric, 0.0))
    LOGGER.info("Metrics saved: %s", output_path)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--indices", type=Path, default=DEFAULT_INDICES)
    parser.add_argument("--ranker", type=Path, default=DEFAULT_RANKER)
    parser.add_argument("--popular", type=Path, default=DEFAULT_POPULAR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--k", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--candidate-limit", type=int, default=100)
    parser.add_argument(
        "--max-baskets",
        type=int,
        default=5_000,
        help="Maximum test baskets; use 0 for the complete test split.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    results = run_evaluation(
        data_path=args.data,
        matrix_path=args.matrix,
        indices_path=args.indices,
        ranker_path=args.ranker,
        popular_path=args.popular,
        output_path=args.output,
        k_list=args.k,
        candidate_limit=args.candidate_limit,
        max_baskets=args.max_baskets,
        seed=args.seed,
    )
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
