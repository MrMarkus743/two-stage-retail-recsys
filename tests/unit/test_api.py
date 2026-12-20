"""Unit tests for the FastAPI recommendation endpoints."""

from dataclasses import dataclass

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app


@dataclass
class FakeRecommendation:
    product_id: int
    product_name: str
    aisle: str
    department: str
    score: float
    is_fallback: bool = False


class FakeRetriever:
    """Small deterministic substitute for the candidate retriever."""

    def retrieve(self, cart_product_ids: list[int], limit: int) -> list[tuple[int, float]]:
        if not cart_product_ids:
            return []
        return [(20, 5.0), (30, 3.0)][:limit]


class FakeRanker:
    """Deterministic ranker substitute; no LightGBM artifact is needed."""

    def predict(self, features):
        # The candidate order is the same as FakeRetriever's output.
        return np.array([0.9, 0.7][: len(features)], dtype=float)


class FakeCatalog:
    def __init__(self) -> None:
        self.metadata = {
            20: {
                "name": "Item 20",
                "aisle": "aisle_2",
                "department": "dep_1",
            },
            30: {
                "name": "Item 30",
                "aisle": "aisle_3",
                "department": "dep_2",
            },
            40: {
                "name": "Popular item",
                "aisle": "aisle_4",
                "department": "dep_2",
            },
        }

    def get_item(self, product_id: int):
        return self.metadata.get(product_id)

    def get_fallback_recommendations(self, exclude_product_ids=None, limit: int = 10):
        excluded = set(exclude_product_ids or [])
        return [pid for pid in [40, 20, 30] if pid not in excluded][:limit]


@pytest.fixture
def test_client() -> TestClient:
    """Build a client with a lightweight fake two-stage recommender."""
    from src.pipeline.recommender import TwoStageRecommender

    recommender = TwoStageRecommender(
        retriever=FakeRetriever(),
        ranker=FakeRanker(),
        catalog=FakeCatalog(),
        candidate_limit=100,
    )
    return TestClient(create_app(recommender=recommender))


def test_health_endpoint_reports_loaded_recommender(test_client: TestClient) -> None:
    response = test_client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "recommender_loaded": True,
    }


def test_recommend_endpoint_returns_ranked_candidates(test_client: TestClient) -> None:
    response = test_client.post(
        "/recommend",
        json={"cart_product_ids": [10], "top_k": 2, "max_per_aisle": 2},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["count"] == 2
    assert len(data["recommendations"]) == 2
    assert data["latency_ms"] >= 0

    first_item = data["recommendations"][0]
    assert first_item == {
        "product_id": 20,
        "product_name": "Item 20",
        "aisle": "aisle_2",
        "department": "dep_1",
        "score": 0.9,
        "is_fallback": False,
    }


def test_recommend_endpoint_uses_popularity_fallback(test_client: TestClient) -> None:
    response = test_client.post(
        "/recommend",
        json={"cart_product_ids": [], "top_k": 1},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["count"] == 1
    assert data["recommendations"][0]["product_id"] == 40
    assert data["recommendations"][0]["is_fallback"] is True


@pytest.mark.parametrize(
    ("payload", "field"),
    [
        ({"cart_product_ids": [10], "top_k": 0}, "top_k"),
        ({"cart_product_ids": [10], "top_k": 101}, "top_k"),
        ({"cart_product_ids": [10], "max_per_aisle": 0}, "max_per_aisle"),
        ({"cart_product_ids": [10], "max_per_aisle": 11}, "max_per_aisle"),
    ],
)
def test_recommend_request_rejects_out_of_range_values(
    test_client: TestClient, payload: dict, field: str
) -> None:
    response = test_client.post("/recommend", json=payload)

    assert response.status_code == 422
    assert any(error["loc"][-1] == field for error in response.json()["detail"])


def test_service_unavailable_when_recommender_is_not_injected() -> None:
    client = TestClient(create_app())

    response = client.post("/recommend", json={"cart_product_ids": [10]})

    assert response.status_code == 503
    assert response.json()["detail"] == "Recommender pipeline is not initialized"


def test_recommend_endpoint_translates_recommender_value_error() -> None:
    class InvalidRecommender:
        def recommend(self, **kwargs):
            raise ValueError("invalid recommendation parameters")

    client = TestClient(create_app(recommender=InvalidRecommender()))

    response = client.post("/recommend", json={"cart_product_ids": [10]})

    assert response.status_code == 422
    assert response.json()["detail"] == "invalid recommendation parameters"
