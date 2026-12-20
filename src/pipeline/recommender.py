"""Orchestrate candidate retrieval, ranking, and fallback recommendations."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.models.ranker import CandidateRanker
from src.models.retrieval import CandidateRetriever
from src.pipeline.catalog import CatalogRepository


@dataclass(frozen=True)
class RecommendationItem:
    """A recommendation enriched with catalog metadata."""

    product_id: int
    product_name: str
    aisle: str
    department: str
    score: float
    is_fallback: bool


class TwoStageRecommender:
    """Combine co-occurrence retrieval, LightGBM ranking, and popularity fallback."""

    def __init__(
        self,
        retriever: CandidateRetriever,
        ranker: CandidateRanker,
        catalog: CatalogRepository,
        candidate_limit: int = 100,
    ) -> None:
        if candidate_limit <= 0:
            raise ValueError("candidate_limit must be positive")

        self._retriever = retriever
        self._ranker = ranker
        self._catalog = catalog
        self._candidate_limit = candidate_limit

    @classmethod
    def from_artifacts(
        cls,
        matrix_path: Path | str = "data/processed/matrix.npz",
        indices_path: Path | str = "data/processed/item_indices.json",
        ranker_path: Path | str = "data/processed/ranker/ranker.txt",
        catalog_path: Path | str = "data/processed/catalog_metadata.json",
        popular_path: Path | str = "data/processed/top_popular.json",
        candidate_limit: int = 100,
    ) -> "TwoStageRecommender":
        """Load all trained model and catalog artifacts from disk."""
        catalog_file = Path(catalog_path)
        popular_file = Path(popular_path)

        if not catalog_file.exists():
            raise FileNotFoundError(f"Catalog metadata not found: {catalog_file}")
        if not popular_file.exists():
            raise FileNotFoundError(f"Popular products not found: {popular_file}")

        retriever = CandidateRetriever.from_artifacts(
            matrix_path=matrix_path,
            indices_path=indices_path,
        )
        ranker = CandidateRanker.load(ranker_path)

        with catalog_file.open("r", encoding="utf-8") as file:
            raw_metadata = json.load(file)
        with popular_file.open("r", encoding="utf-8") as file:
            popular_payload = json.load(file)

        if not isinstance(raw_metadata, dict):
            raise ValueError("Catalog metadata artifact must contain a JSON object")
        if (
            not isinstance(popular_payload, dict)
            or "top_popular" not in popular_payload
        ):
            raise ValueError("Popular products artifact is missing 'top_popular'")

        metadata = {
            int(product_id): item
            for product_id, item in raw_metadata.items()
        }
        top_popular = [
            int(product_id) for product_id in popular_payload["top_popular"]
        ]
        catalog = CatalogRepository(metadata=metadata, top_popular=top_popular)

        return cls(
            retriever=retriever,
            ranker=ranker,
            catalog=catalog,
            candidate_limit=candidate_limit,
        )

    def recommend(
        self,
        cart_product_ids: list[int],
        top_k: int = 10,
        max_per_aisle: int = 3,
    ) -> list[RecommendationItem]:
        """Return ranked recommendations, filling shortages with popular products."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if max_per_aisle <= 0:
            raise ValueError("max_per_aisle must be positive")

        cart_ids = {int(product_id) for product_id in cart_product_ids}
        candidates = self._retriever.retrieve(
            cart_product_ids=list(cart_ids),
            limit=max(self._candidate_limit, top_k),
        )

        recommendations: list[RecommendationItem] = []
        selected_ids: set[int] = set()
        aisle_counts: dict[str, int] = {}

        if candidates:
            features = pd.DataFrame(
                {
                    "retrieval_score": [score for _, score in candidates],
                    "basket_size": [len(cart_ids)] * len(candidates),
                },
                columns=["retrieval_score", "basket_size"],
            )
            scores = self._ranker.predict(features)
            ranked_indices = np.argsort(-scores, kind="stable")

            for candidate_index in ranked_indices:
                product_id, _ = candidates[int(candidate_index)]
                metadata = self._catalog.get_item(product_id)
                if metadata is None:
                    continue

                aisle = metadata.get("aisle") or "Unknown"
                if aisle_counts.get(aisle, 0) >= max_per_aisle:
                    continue

                recommendations.append(
                    RecommendationItem(
                        product_id=product_id,
                        product_name=metadata.get("name") or "Unknown product",
                        aisle=aisle,
                        department=metadata.get("department") or "Unknown",
                        score=float(scores[int(candidate_index)]),
                        is_fallback=False,
                    )
                )
                selected_ids.add(product_id)
                aisle_counts[aisle] = aisle_counts.get(aisle, 0) + 1

                if len(recommendations) >= top_k:
                    return recommendations

        remaining = top_k - len(recommendations)
        excluded_ids = cart_ids | selected_ids
        fallback_ids = self._catalog.get_fallback_recommendations(
            exclude_product_ids=excluded_ids,
            limit=max(remaining * 10, remaining),
        )

        for product_id in fallback_ids:
            metadata: dict[str, Any] | None = self._catalog.get_item(product_id)
            if metadata is None:
                continue

            aisle = metadata.get("aisle") or "Unknown"
            if aisle_counts.get(aisle, 0) >= max_per_aisle:
                continue

            recommendations.append(
                RecommendationItem(
                    product_id=product_id,
                    product_name=metadata.get("name") or "Unknown product",
                    aisle=aisle,
                    department=metadata.get("department") or "Unknown",
                    score=0.0,
                    is_fallback=True,
                )
            )
            aisle_counts[aisle] = aisle_counts.get(aisle, 0) + 1

            if len(recommendations) >= top_k:
                break

        return recommendations
