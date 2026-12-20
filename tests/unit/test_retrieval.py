
"""Unit tests for candidate retrieval."""

import json

import numpy as np
import pytest
import scipy.sparse as sp

from src.models.retrieval import CandidateRetriever


@pytest.fixture
def matrix() -> sp.csr_matrix:
    """Small co-occurrence matrix for deterministic retrieval tests."""
    return sp.csr_matrix(
        np.array(
            [
                [0, 0, 4, 1, 2],
                [0, 0, 3, 5, 1],
                [4, 3, 0, 0, 0],
                [1, 5, 0, 0, 0],
                [2, 1, 0, 0, 0],
            ],
            dtype=np.float64,
        )
    )


@pytest.fixture
def mappings() -> tuple[dict[int, int], dict[int, int]]:
    """Product ID mappings for the test matrix."""
    item_to_idx = {
        101: 0,
        205: 1,
        309: 2,
        412: 3,
        518: 4,
    }
    idx_to_item = {idx: product_id for product_id, idx in item_to_idx.items()}
    return item_to_idx, idx_to_item


@pytest.fixture
def retriever(
    matrix: sp.csr_matrix,
    mappings: tuple[dict[int, int], dict[int, int]],
) -> CandidateRetriever:
    item_to_idx, idx_to_item = mappings
    return CandidateRetriever(matrix, item_to_idx, idx_to_item)


def test_retrieve_returns_candidates_by_score(
    retriever: CandidateRetriever,
) -> None:
    candidates = retriever.retrieve([101, 205], limit=3)

    assert candidates == [
        (309, 7.0),
        (412, 6.0),
        (518, 3.0),
    ]


def test_retrieve_excludes_cart_items(
    retriever: CandidateRetriever,
) -> None:
    candidates = retriever.retrieve([101, 205], limit=10)
    candidate_ids = {product_id for product_id, _ in candidates}

    assert candidate_ids.isdisjoint({101, 205})


def test_duplicate_cart_items_do_not_change_results(
    retriever: CandidateRetriever,
) -> None:
    regular = retriever.retrieve([101, 205], limit=10)
    duplicated = retriever.retrieve([101, 205, 101, 205], limit=10)

    assert duplicated == regular


def test_unknown_products_are_ignored(
    retriever: CandidateRetriever,
) -> None:
    candidates = retriever.retrieve([101, 999999], limit=10)

    assert candidates == retriever.retrieve([101], limit=10)


def test_unknown_only_cart_returns_empty_list(
    retriever: CandidateRetriever,
) -> None:
    assert retriever.retrieve([999999], limit=10) == []


def test_empty_cart_returns_empty_list(
    retriever: CandidateRetriever,
) -> None:
    assert retriever.retrieve([], limit=10) == []


@pytest.mark.parametrize("limit", [0, -1, -100])
def test_invalid_limit_raises_error(
    retriever: CandidateRetriever,
    limit: int,
) -> None:
    with pytest.raises(ValueError, match="limit must be positive"):
        retriever.retrieve([101], limit=limit)


def test_non_csr_matrix_raises_error(
    mappings: tuple[dict[int, int], dict[int, int]],
) -> None:
    item_to_idx, idx_to_item = mappings
    matrix = sp.csc_matrix(np.eye(5))

    with pytest.raises(TypeError, match="CSR"):
        CandidateRetriever(matrix, item_to_idx, idx_to_item)


def test_non_square_matrix_raises_error(
    mappings: tuple[dict[int, int], dict[int, int]],
) -> None:
    item_to_idx, idx_to_item = mappings
    matrix = sp.csr_matrix(np.zeros((5, 4)))

    with pytest.raises(ValueError, match="square"):
        CandidateRetriever(matrix, item_to_idx, idx_to_item)


def test_mapping_size_must_match_matrix(
    matrix: sp.csr_matrix,
) -> None:
    item_to_idx = {101: 0}
    idx_to_item = {0: 101}

    with pytest.raises(ValueError, match="Mapping size"):
        CandidateRetriever(matrix, item_to_idx, idx_to_item)


def test_mappings_must_be_inverse(
    matrix: sp.csr_matrix,
) -> None:
    item_to_idx = {
        101: 0,
        205: 1,
        309: 2,
        412: 3,
        518: 4,
    }
    idx_to_item = {
        0: 101,
        1: 205,
        2: 309,
        3: 412,
        4: 999,
    }

    with pytest.raises(ValueError, match="not inverse"):
        CandidateRetriever(matrix, item_to_idx, idx_to_item)


def test_from_artifacts_loads_matrix_and_mappings(
    tmp_path,
    matrix: sp.csr_matrix,
    mappings: tuple[dict[int, int], dict[int, int]],
) -> None:
    matrix_path = tmp_path / "matrix.npz"
    indices_path = tmp_path / "item_indices.json"

    item_to_idx, idx_to_item = mappings

    sp.save_npz(matrix_path, matrix)

    with indices_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "item_to_idx": item_to_idx,
                "idx_to_item": idx_to_item,
            },
            file,
        )

    retriever = CandidateRetriever.from_artifacts(
        matrix_path=matrix_path,
        indices_path=indices_path,
    )

    assert retriever.retrieve([101, 205], limit=3) == [
        (309, 7.0),
        (412, 6.0),
        (518, 3.0),
    ]


def test_from_artifacts_raises_for_missing_matrix(
    tmp_path,
) -> None:
    indices_path = tmp_path / "item_indices.json"
    indices_path.write_text("{}", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="Matrix file not found"):
        CandidateRetriever.from_artifacts(
            matrix_path=tmp_path / "missing.npz",
            indices_path=indices_path,
        )


def test_from_artifacts_raises_for_missing_mappings(
    tmp_path,
    matrix: sp.csr_matrix,
) -> None:
    matrix_path = tmp_path / "matrix.npz"
    sp.save_npz(matrix_path, matrix)

    with pytest.raises(FileNotFoundError, match="Index mapping file not found"):
        CandidateRetriever.from_artifacts(
            matrix_path=matrix_path,
            indices_path=tmp_path / "missing.json",
        )
