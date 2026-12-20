"""FastAPI application for the two-stage retail recommender."""

import time
from typing import Any

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from src.pipeline.recommender import TwoStageRecommender


class RecommendRequest(BaseModel):
    """Request payload for the recommendation endpoint."""

    cart_product_ids: list[int] = Field(
        default_factory=list,
        description="Product IDs currently present in the basket",
    )
    top_k: int = Field(
        default=10,
        gt=0,
        le=100,
        description="Number of products to recommend",
    )
    max_per_aisle: int = Field(
        default=3,
        gt=0,
        le=10,
        description="Maximum number of recommendations from one aisle",
    )


class RecommendationItemResponse(BaseModel):
    """One recommendation returned by the API."""

    product_id: int
    product_name: str
    aisle: str
    department: str
    score: float
    is_fallback: bool


class RecommendResponse(BaseModel):
    """Recommendation response with basic serving latency."""

    recommendations: list[RecommendationItemResponse]
    count: int
    latency_ms: float


def create_app(recommender: TwoStageRecommender | None = None) -> FastAPI:
    """Create the API application.

    The recommender is injected to keep application construction independent
    from model artifact loading and make endpoint tests deterministic.
    """
    app = FastAPI(
        title="Two-Stage Retail Recommendation API",
        version="1.0.0",
        description=(
            "Basket completion API using co-occurrence candidate retrieval, "
            "LightGBM ranking, and popularity fallback."
        ),
    )
    app.state.recommender = recommender

    @app.get("/health", status_code=status.HTTP_200_OK)
    def health_check() -> dict[str, Any]:
        rec = getattr(app.state, "recommender", None)
        return {
            "status": "healthy",
            "recommender_loaded": rec is not None,
        }

    @app.post(
        "/recommend",
        response_model=RecommendResponse,
        status_code=status.HTTP_200_OK,
    )
    def get_recommendations(payload: RecommendRequest) -> RecommendResponse:
        rec: TwoStageRecommender | None = getattr(app.state, "recommender", None)
        if rec is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Recommender pipeline is not initialized",
            )

        start_time = time.perf_counter()
        try:
            items = rec.recommend(
                cart_product_ids=payload.cart_product_ids,
                top_k=payload.top_k,
                max_per_aisle=payload.max_per_aisle,
            )
        except ValueError as err:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(err),
            ) from err

        latency_ms = (time.perf_counter() - start_time) * 1000.0
        response_items = [
            RecommendationItemResponse(
                product_id=item.product_id,
                product_name=item.product_name,
                aisle=item.aisle,
                department=item.department,
                score=round(float(item.score), 4),
                is_fallback=item.is_fallback,
            )
            for item in items
        ]

        return RecommendResponse(
            recommendations=response_items,
            count=len(response_items),
            latency_ms=round(latency_ms, 2),
        )

    return app


# Model artifacts are loaded by the serving entry point and injected here.
# Keeping the module-level app uninitialized allows imports and tests to work
# when trained artifacts are not present.
app = create_app()
