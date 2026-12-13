"""Unit tests for FastAPI endpoints."""

import pytest
import scipy.sparse as sp
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.pipeline.catalog import CatalogRepository
from src.pipeline.recommender import TwoStageRecommender


@pytest.fixture
def test_client() -> TestClient:
    """Fixture providing a TestClient with an initialized synthetic recommender."""
    mat = sp.lil_matrix((50, 50), dtype=float)
    mat[10, 20] = 5.0
    mat[10, 30] = 3.0

    catalog = CatalogRepository(
        metadata={
            10: {"name": "Item 10", "aisle": "aisle_1", "aisle_id": 1, "department": "dep_1"},
            20: {"name": "Item 20", "aisle": "aisle_2", "aisle_id": 2, "department": "dep_1"},
            30: {"name": "Item 30", "aisle": "aisle_3", "aisle_id": 3, "department": "dep_2"},
        },
        top_popular=[20, 30, 10],
    )
    recommender = TwoStageRecommender(mat.tocsr(), catalog)
    app = create_app(recommender=recommender)
    return TestClient(app)


def test_health_endpoint(test_client: TestClient) -> None:
    """Verifies that /health returns 200 OK and correct service status."""
    response = test_client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["recommender_loaded"] is True


def test_recommend_endpoint_success(test_client: TestClient) -> None:
    """Verifies /recommend produces formatted recommendations with latency."""
    response = test_client.post(
        "/recommend",
        json={"cart_product_ids": [10], "top_k": 2, "max_per_aisle": 2},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["count"] == 2
    assert "latency_ms" in data
    assert len(data["recommendations"]) == 2

    first_item = data["recommendations"][0]
    assert first_item["product_id"] == 20
    assert first_item["product_name"] == "Item 20"
    assert first_item["score"] == 5.0
    assert not first_item["is_fallback"]


def test_recommend_endpoint_cold_start(test_client: TestClient) -> None:
    """Verifies that empty cart returns fallback items via API."""
    response = test_client.post(
        "/recommend",
        json={"cart_product_ids": [], "top_k": 2},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["count"] == 2
    assert all(item["is_fallback"] for item in data["recommendations"])


def test_recommend_validation_error_on_invalid_top_k(test_client: TestClient) -> None:
    """Verifies that non-positive top_k returns 422 Unprocessable Entity."""
    response = test_client.post(
        "/recommend",
        json={"cart_product_ids": [10], "top_k": 0},
    )
    assert response.status_code == 422


def test_service_unavailable_when_no_recommender() -> None:
    """Verifies 503 error when recommender is uninitialized."""
    uninitialized_app = create_app(recommender=None)
    client = TestClient(uninitialized_app)
    response = client.post("/recommend", json={"cart_product_ids": [10]})
    assert response.status_code == 503
