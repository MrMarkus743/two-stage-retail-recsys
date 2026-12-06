"""Two-Stage Recommendation Pipeline for Basket Completion.

Combines Stage 1 (Candidate Retrieval via CSR Matrix & Min-Heap)
and Stage 2 (Rule-Based Ranking, Deduplication, and Aisle Diversity Filtering).
"""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from src.core.heap_selector import TopKHeapSelector
from src.pipeline.catalog import CatalogRepository


@dataclass(slots=True)
class RecommendationItem:
    """Enriched recommendation item model."""

    product_id: int
    product_name: str
    aisle: str
    department: str
    score: float
    is_fallback: bool = False


class TwoStageRecommender:
    """Orchestrates candidate retrieval and rule-based ranking for basket completion."""

    def __init__(
        self,
        cooccurrence_matrix: sp.csr_matrix,
        catalog: CatalogRepository,
        id_to_idx: dict[int, int] | None = None,
        idx_to_id: dict[int, int] | None = None,
    ) -> None:
        """Initializes the recommender with matrices and catalog lookup.

        Args:
            cooccurrence_matrix: Sparse CSR matrix of co-occurrences (N, N).
            catalog: CatalogRepository instance for O(1) metadata & fallback.
            id_to_idx: Optional mapping from product_id to matrix row index.
            idx_to_id: Optional mapping from matrix row index to product_id.

        Raises:
            ValueError: If mapping dictionaries are partially provided or mismatched.
        """
        if (id_to_idx is None) != (idx_to_id is None):
            raise ValueError(
                "Both id_to_idx and idx_to_id must be provided together or both set to None"
            )

        if id_to_idx is not None and idx_to_id is not None:
            if len(id_to_idx) != len(idx_to_id):
                raise ValueError(
                    f"id_to_idx and idx_to_id size mismatch: {len(id_to_idx)} vs {len(idx_to_id)}"
                )

            for product_id, matrix_idx in id_to_idx.items():
                if idx_to_id.get(matrix_idx) != product_id:
                    raise ValueError("ID mappings are not inverse to each other")

        self._matrix = cooccurrence_matrix
        self._catalog = catalog
        self._id_to_idx = id_to_idx
        self._idx_to_id = idx_to_id

    def _to_matrix_idx(self, product_id: int) -> int | None:
        if self._id_to_idx is not None:
            return self._id_to_idx.get(product_id)
        return product_id if 0 <= product_id < self._matrix.shape[0] else None

    def _to_product_id(self, matrix_idx: int) -> int:
        if self._idx_to_id is not None:
            return self._idx_to_id[matrix_idx]
        return matrix_idx

    def _retrieve_candidates(
        self,
        valid_indices: list[int],
        retrieval_limit: int,
    ) -> list[tuple[int, float]]:
        """Stage 1: Extracts and aggregates candidates using TopKHeapSelector."""
        if not valid_indices:
            return []

        # Извлекаем и суммируем строки корзины в разреженном виде
        cart_rows = self._matrix[valid_indices]
        aggregated_scores = np.array(cart_rows.sum(axis=0)).ravel()

        # Зануляем товары корзины, чтобы они не попали в кандидаты
        for idx in valid_indices:
            aggregated_scores[idx] = 0.0

        candidate_indices = np.flatnonzero(aggregated_scores)
        if len(candidate_indices) == 0:
            return []

        selector = TopKHeapSelector(k=retrieval_limit)
        for idx in candidate_indices:
            score = float(aggregated_scores[idx])
            product_id = self._to_product_id(int(idx))
            selector.push(item_id=product_id, score=score)

        return selector.get_top_k()

    def _apply_business_rules(
        self,
        candidates: list[tuple[int, float]],
        cart_set: set[int],
        top_k: int,
        max_per_aisle: int,
        aisle_counts: dict[int | str, int],
    ) -> list[RecommendationItem]:
        """Stage 2: Applies deduplication and Aisle Diversity constraints."""
        selected: list[RecommendationItem] = []

        for product_id, score in candidates:
            if product_id in cart_set:
                continue

            item_meta = self._catalog.get_item(product_id)
            if item_meta is None:
                continue

            aisle_key = item_meta.get("aisle_id", item_meta.get("aisle", "unknown"))
            current_count = aisle_counts.get(aisle_key, 0)
            if current_count >= max_per_aisle:
                continue

            aisle_counts[aisle_key] = current_count + 1
            # Согласовано с catalog.py: используем 'name', поддерживая 'product_name' как fallback
            name = str(
                item_meta.get("name", item_meta.get("product_name", f"Product {product_id}"))
            )

            selected.append(
                RecommendationItem(
                    product_id=product_id,
                    product_name=name,
                    aisle=str(item_meta.get("aisle", "unknown")),
                    department=str(item_meta.get("department", "unknown")),
                    score=score,
                    is_fallback=False,
                )
            )

            if len(selected) >= top_k:
                break

        return selected

    def _fill_with_fallback(
        self,
        already_selected: list[RecommendationItem],
        cart_set: set[int],
        top_k: int,
        max_per_aisle: int,
        aisle_counts: dict[int | str, int],
    ) -> list[RecommendationItem]:
        """Backfills remaining slots with popular items while strictly respecting Aisle Diversity."""
        needed = top_k - len(already_selected)
        if needed <= 0:
            return already_selected

        excluded = cart_set | {item.product_id for item in already_selected}
        # Запрашиваем расширенный пул бестселлеров, чтобы было из чего фильтровать по aisle
        fallback_limit = max(needed * 10, 100)
        fallback_ids = self._catalog.get_fallback_recommendations(
            exclude_product_ids=excluded,
            limit=fallback_limit,
        )

        for pid in fallback_ids:
            item_meta = self._catalog.get_item(pid)
            if item_meta is None:
                continue

            aisle_key = item_meta.get("aisle_id", item_meta.get("aisle", "unknown"))
            current_count = aisle_counts.get(aisle_key, 0)
            if current_count >= max_per_aisle:
                continue

            aisle_counts[aisle_key] = current_count + 1
            name = str(item_meta.get("name", item_meta.get("product_name", f"Product {pid}")))

            already_selected.append(
                RecommendationItem(
                    product_id=pid,
                    product_name=name,
                    aisle=str(item_meta.get("aisle", "unknown")),
                    department=str(item_meta.get("department", "unknown")),
                    score=0.0,
                    is_fallback=True,
                )
            )

            if len(already_selected) >= top_k:
                break

        return already_selected

    def recommend(
        self,
        cart_product_ids: list[int],
        top_k: int = 10,
        retrieval_limit: int = 100,
        max_per_aisle: int = 2,
    ) -> list[RecommendationItem]:
        """Generates Top-K recommendations for a given cart.

        Args:
            cart_product_ids: List of integer product IDs in user's cart.
            top_k: Final number of items to recommend (top_k > 0).
            retrieval_limit: Capacity of Stage 1 candidate pool (retrieval_limit > 0).
            max_per_aisle: Maximum items allowed from the same aisle (max_per_aisle > 0).

        Returns:
            List of RecommendationItem objects sorted by relevance.

        Raises:
            ValueError: If numeric arguments violate positive constraint bounds.
        """
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if retrieval_limit <= 0:
            raise ValueError(f"retrieval_limit must be positive, got {retrieval_limit}")
        if max_per_aisle <= 0:
            raise ValueError(f"max_per_aisle must be positive, got {max_per_aisle}")

        cart_set = set(cart_product_ids)
        # Дедупликация ID корзины с сохранением порядка для исключения искажения скоров
        unique_cart_ids = list(dict.fromkeys(cart_product_ids))

        valid_indices = [
            idx for pid in unique_cart_ids if (idx := self._to_matrix_idx(pid)) is not None
        ]

        aisle_counts: dict[int | str, int] = {}

        # Холодный старт: пустая корзина или товары отсутствуют в матрице
        if not valid_indices:
            return self._fill_with_fallback([], cart_set, top_k, max_per_aisle, aisle_counts)

        # Stage 1: Retrieval
        candidates = self._retrieve_candidates(valid_indices, retrieval_limit)

        # Stage 2: Ranking & Aisle Diversity
        results = self._apply_business_rules(
            candidates, cart_set, top_k, max_per_aisle, aisle_counts
        )

        # Дозаполнение при нехватке кандидатов
        if len(results) < top_k:
            results = self._fill_with_fallback(
                results, cart_set, top_k, max_per_aisle, aisle_counts
            )

        return results
