"""Unit tests for TwoStageRecommender verifying retrieval, ranking, and diversity."""

import pytest
import scipy.sparse as sp

from src.pipeline.catalog import CatalogRepository
from src.pipeline.recommender import RecommendationItem, TwoStageRecommender


@pytest.fixture
def mock_catalog() -> CatalogRepository:
    """Provides a synthetic catalog repository with known products matching catalog schema."""
    metadata = {
        10: {
            "name": "Organic Banana",
            "aisle": "fresh fruits",
            "aisle_id": 1,
            "department": "produce",
        },
        20: {
            "name": "Organic Fuji Apple",
            "aisle": "fresh fruits",
            "aisle_id": 1,
            "department": "produce",
        },
        30: {
            "name": "Organic Orange",
            "aisle": "fresh fruits",
            "aisle_id": 1,
            "department": "produce",
        },
        40: {
            "name": "Whole Milk",
            "aisle": "milk",
            "aisle_id": 2,
            "department": "dairy eggs",
        },
        50: {
            "name": "Sourdough Bread",
            "aisle": "bakery",
            "aisle_id": 3,
            "department": "bakery",
        },
        60: {
            "name": "Chocolate Chip Cookies",
            "aisle": "bakery",
            "aisle_id": 3,
            "department": "bakery",
        },
    }
    top_popular = [10, 20, 30, 40, 50, 60]
    return CatalogRepository(metadata=metadata, top_popular=top_popular)


@pytest.fixture
def mock_cooccurrence_matrix() -> sp.csr_matrix:
    """Provides a synthetic 70x70 CSR co-occurrence matrix."""
    mat = sp.lil_matrix((70, 70), dtype=float)
    # Товар 10 связан с 20 (вес 15.0), с 30 (вес 12.0) и с 40 (вес 8.0)
    mat[10, 20] = 15.0
    mat[10, 30] = 12.0
    mat[10, 40] = 8.0

    # Товар 40 связан с 50 (вес 9.0)
    mat[40, 50] = 9.0

    return mat.tocsr()


def test_recommend_happy_path(
    mock_cooccurrence_matrix: sp.csr_matrix, mock_catalog: CatalogRepository
) -> None:
    """Verifies candidate retrieval, sorting by score, and correct name mapping."""
    recommender = TwoStageRecommender(mock_cooccurrence_matrix, mock_catalog)
    recs = recommender.recommend(cart_product_ids=[10], top_k=2, max_per_aisle=2)

    assert len(recs) == 2
    assert isinstance(recs[0], RecommendationItem)
    assert recs[0].product_id == 20
    # Проверка устранения FAIL: имя берется из ключа "name"
    assert recs[0].product_name == "Organic Fuji Apple"
    assert recs[0].score == pytest.approx(15.0)
    assert not recs[0].is_fallback

    assert recs[1].product_id == 30
    assert recs[1].product_name == "Organic Orange"
    assert recs[1].score == pytest.approx(12.0)


def test_cart_duplicates_do_not_skew_scores(
    mock_cooccurrence_matrix: sp.csr_matrix, mock_catalog: CatalogRepository
) -> None:
    """Verifies that duplicate items in the cart do not duplicate score accumulations."""
    recommender = TwoStageRecommender(mock_cooccurrence_matrix, mock_catalog)

    recs_single = recommender.recommend(cart_product_ids=[10], top_k=1)
    recs_duplicated = recommender.recommend(cart_product_ids=[10, 10, 10], top_k=1)

    assert len(recs_single) == 1
    assert len(recs_duplicated) == 1
    assert recs_single[0].product_id == recs_duplicated[0].product_id
    assert recs_single[0].score == pytest.approx(recs_duplicated[0].score)


def test_cart_deduplication(
    mock_cooccurrence_matrix: sp.csr_matrix, mock_catalog: CatalogRepository
) -> None:
    """Verifies that products in the cart are excluded from recommendations."""
    recommender = TwoStageRecommender(mock_cooccurrence_matrix, mock_catalog)
    recs = recommender.recommend(cart_product_ids=[10, 20], top_k=2, max_per_aisle=2)

    recommended_ids = [r.product_id for r in recs]
    assert 10 not in recommended_ids
    assert 20 not in recommended_ids
    assert recommended_ids == [30, 40]


def test_empty_cart_cold_start(
    mock_cooccurrence_matrix: sp.csr_matrix, mock_catalog: CatalogRepository
) -> None:
    """Verifies that an empty cart triggers pure fallback respecting diversity."""
    recommender = TwoStageRecommender(mock_cooccurrence_matrix, mock_catalog)
    # top_popular = [10, 20, 30, 40, 50, 60]. 10, 20, 30 имеют aisle_id=1.
    # При max_per_aisle=1: берем 10 (aisle 1), пропускаем 20 и 30, берем 40 (aisle 2), берем 50 (aisle 3).
    recs = recommender.recommend(cart_product_ids=[], top_k=3, max_per_aisle=1)

    assert len(recs) == 3
    assert all(r.is_fallback for r in recs)
    assert all(r.score == 0.0 for r in recs)
    assert [r.product_id for r in recs] == [10, 40, 50]


def test_fallback_respects_aisle_diversity_on_backfill(
    mock_catalog: CatalogRepository,
) -> None:
    """Verifies that fallback backfill strictly respects max_per_aisle and already picked aisles."""
    # Изолированная матрица: товар 10 связан ТОЛЬКО с товарами 20 и 30 (оба из aisle 1)
    mat = sp.lil_matrix((70, 70), dtype=float)
    mat[10, 20] = 15.0
    mat[10, 30] = 12.0
    recommender = TwoStageRecommender(mat.tocsr(), mock_catalog)

    # Запрашиваем top_k=3 при max_per_aisle=1:
    # 1. Из матрицы проходит 20 (aisle 1), а 30 отсекается по лимиту полки. Кандидаты матрицы исчерпаны.
    # 2. Fallback обязан пропустить 10 (в корзине) и 30 (aisle 1 уже занят товаром 20),
    #    и добрать 40 (aisle 2) и 50 (aisle 3) с флагом is_fallback=True.
    recs = recommender.recommend(cart_product_ids=[10], top_k=3, max_per_aisle=1)

    assert len(recs) == 3
    assert recs[0].product_id == 20
    assert not recs[0].is_fallback

    assert recs[1].product_id == 40
    assert recs[1].is_fallback

    assert recs[2].product_id == 50
    assert recs[2].is_fallback

    aisles = [r.aisle for r in recs]
    assert len(set(aisles)) == len(aisles)


def test_unknown_products_in_cart_triggers_fallback(
    mock_cooccurrence_matrix: sp.csr_matrix, mock_catalog: CatalogRepository
) -> None:
    """Verifies that cart with IDs out of bounds triggers fallback cleanly."""
    recommender = TwoStageRecommender(mock_cooccurrence_matrix, mock_catalog)
    recs = recommender.recommend(cart_product_ids=[999, 1000], top_k=2, max_per_aisle=1)

    assert len(recs) == 2
    assert all(r.is_fallback for r in recs)
    assert [r.product_id for r in recs] == [10, 40]


def test_aisle_diversity_filtering_matrix_candidates(
    mock_cooccurrence_matrix: sp.csr_matrix, mock_catalog: CatalogRepository
) -> None:
    """Verifies that matrix candidates exceeding max_per_aisle are skipped."""
    recommender = TwoStageRecommender(mock_cooccurrence_matrix, mock_catalog)
    # Кандидаты товара 10: 20 (aisle 1, score 15), 30 (aisle 1, score 12), 40 (aisle 2, score 8)
    # При max_per_aisle=1: берем 20, пропускаем 30, берем 40
    recs = recommender.recommend(cart_product_ids=[10], top_k=2, max_per_aisle=1)

    assert [r.product_id for r in recs] == [20, 40]


def test_custom_id_to_index_mappings() -> None:
    """Verifies correct index translation when matrix indices do not equal product IDs."""
    small_mat = sp.csr_matrix([[0.0, 5.0], [5.0, 0.0]])
    id_to_idx = {100: 0, 200: 1}
    idx_to_id = {0: 100, 1: 200}

    metadata = {
        100: {"name": "Item 100", "aisle": "aisle_a", "aisle_id": 1, "department": "dep_a"},
        200: {"name": "Item 200", "aisle": "aisle_b", "aisle_id": 2, "department": "dep_b"},
    }
    catalog = CatalogRepository(metadata=metadata, top_popular=[100, 200])

    recommender = TwoStageRecommender(
        small_mat,
        catalog,
        id_to_idx=id_to_idx,
        idx_to_id=idx_to_id,
    )

    recs = recommender.recommend(cart_product_ids=[100], top_k=1)
    assert len(recs) == 1
    assert recs[0].product_id == 200
    assert recs[0].product_name == "Item 200"
    assert recs[0].score == pytest.approx(5.0)


def test_mismatched_index_mappings_raise_error(mock_catalog: CatalogRepository) -> None:
    """Verifies that invalid or asymmetric mappings raise ValueError in constructor."""
    mat = sp.csr_matrix([[0.0, 1.0], [1.0, 0.0]])

    with pytest.raises(ValueError, match="Both id_to_idx and idx_to_id must be provided"):
        TwoStageRecommender(mat, mock_catalog, id_to_idx={10: 0}, idx_to_id=None)

    with pytest.raises(ValueError, match="size mismatch"):
        TwoStageRecommender(
            mat,
            mock_catalog,
            id_to_idx={10: 0, 20: 1},
            idx_to_id={0: 10},
        )


def test_invalid_parameters_raise_error(
    mock_cooccurrence_matrix: sp.csr_matrix, mock_catalog: CatalogRepository
) -> None:
    """Verifies that non-positive parameters raise ValueError."""
    recommender = TwoStageRecommender(mock_cooccurrence_matrix, mock_catalog)

    with pytest.raises(ValueError, match="top_k must be positive"):
        recommender.recommend(cart_product_ids=[10], top_k=0)

    with pytest.raises(ValueError, match="retrieval_limit must be positive"):
        recommender.recommend(cart_product_ids=[10], retrieval_limit=0)

    with pytest.raises(ValueError, match="max_per_aisle must be positive"):
        recommender.recommend(cart_product_ids=[10], max_per_aisle=-1)
