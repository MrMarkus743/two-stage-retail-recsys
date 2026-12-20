"""Integration-style unit tests for the in-memory recommendation pipeline."""

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.models.retrieval import CandidateRetriever
from src.pipeline.catalog import CatalogRepository
from src.pipeline.recommender import TwoStageRecommender


class StubRanker:
    """Deterministic ranker stub; keeps tests independent of LightGBM training."""

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return features["retrieval_score"].to_numpy(dtype=np.float64)


def _build_recommender() -> TwoStageRecommender:
    matrix = sp.csr_matrix(
        np.array(
            [
                [0, 8, 6, 4, 0, 0],
                [0, 0, 0, 0, 0, 0],
                [8, 0, 0, 0, 0, 0],
                [6, 0, 0, 0, 0, 0],
                [4, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
            ],
            dtype=np.float64,
        )
    )
    item_to_idx = {product_id: product_id - 1 for product_id in range(1, 7)}
    idx_to_item = {idx: product_id for product_id, idx in item_to_idx.items()}
    retriever = CandidateRetriever(matrix, item_to_idx, idx_to_item)
    metadata = {
        1: {"name": "Cart item", "aisle": "A", "department": "D"},
        2: {"name": "Candidate 2", "aisle": "B", "department": "D"},
        3: {"name": "Candidate 3", "aisle": "C", "department": "D"},
        4: {"name": "Candidate 4", "aisle": "C", "department": "D"},
        5: {"name": "Popular 5", "aisle": "E", "department": "D"},
        6: {"name": "Popular 6", "aisle": "F", "department": "D"},
    }
    catalog = CatalogRepository(metadata, top_popular=[1, 5, 6, 2, 3, 4])
    return TwoStageRecommender(retriever, StubRanker(), catalog, candidate_limit=10)


def test_recommender_runs_retrieval_ranker_and_catalog() -> None:
    results = _build_recommender().recommend([1], top_k=3)
    assert [item.product_id for item in results] == [2, 3, 4]
    assert all(not item.is_fallback for item in results)
    assert [item.product_name for item in results] == ["Candidate 2", "Candidate 3", "Candidate 4"]


def test_recommender_fills_shortage_with_popularity_fallback() -> None:
    results = _build_recommender().recommend([1], top_k=5, max_per_aisle=3)
    assert [item.product_id for item in results] == [2, 3, 4, 5, 6]
    assert [item.is_fallback for item in results] == [False, False, False, True, True]


def test_recommender_excludes_cart_items_from_fallback() -> None:
    results = _build_recommender().recommend([1, 5], top_k=5)
    result_ids = {item.product_id for item in results}
    assert 1 not in result_ids
    assert 5 not in result_ids


def test_recommender_respects_max_per_aisle() -> None:
    results = _build_recommender().recommend([1], top_k=3, max_per_aisle=1)
    assert len(results) == 3
    assert [item.product_id for item in results] == [2, 3, 5]
    assert len({item.aisle for item in results}) == len(results)


def test_recommender_uses_fallback_for_unknown_cart() -> None:
    results = _build_recommender().recommend([99999], top_k=2)
    assert [item.product_id for item in results] == [1, 5]
    assert all(item.is_fallback for item in results)
