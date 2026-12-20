"""Unit tests for candidate retrieval."""

import json

import numpy as np
import pytest
import scipy.sparse as sp

from src.models.retrieval import CandidateRetriever


@pytest.fixture
def matrix() -> sp.csr_matrix:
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
    item_to_idx = {101: 0, 205: 1, 309: 2, 412: 3, 518: 4}
    return item_to_idx, {idx: product_id for product_id, idx in item_to_idx.items()}


@pytest.fixture
def retriever(
    matrix: sp.csr_matrix,
    mappings: tuple[dict[int, int], dict[int, int]],
) -> CandidateRetriever:
    return CandidateRetriever(matrix, *mappings)


def test_retrieve_returns_candidates_by_score(retriever: CandidateRetriever) -> None:
    assert retriever.retrieve([101, 205], limit=3) == [(309, 7.0), (412, 6.0), (518, 3.0)]


def test_retrieve_excludes_cart_items(retriever: CandidateRetriever) -> None:
    result = retriever.retrieve([101, 205], limit=10)
    assert {product_id for product_id, _ in result}.isdisjoint({101, 205})


def test_duplicate_cart_items_do_not_change_results(retriever: CandidateRetriever) -> None:
    assert retriever.retrieve([101, 205, 101, 205]) == retriever.retrieve([101, 205])


def test_unknown_products_are_ignored(retriever: CandidateRetriever) -> None:
    assert retriever.retrieve([101, 999999]) == retriever.retrieve([101])


def test_unknown_only_cart_returns_empty_list(retriever: CandidateRetriever) -> None:
    assert retriever.retrieve([999999]) == []


def test_empty_cart_returns_empty_list(retriever: CandidateRetriever) -> None:
    assert retriever.retrieve([]) == []


@pytest.mark.parametrize("limit", [0, -1, -100])
def test_invalid_limit_raises_error(retriever: CandidateRetriever, limit: int) -> None:
    with pytest.raises(ValueError, match="limit must be positive"):
        retriever.retrieve([101], limit=limit)


def test_equal_scores_are_broken_by_ascending_product_id() -> None:
    matrix = sp.csr_matrix(
        np.array(
            [
                [0, 0, 5, 5, 5],
                [0, 0, 0, 0, 0],
                [5, 0, 0, 0, 0],
                [5, 0, 0, 0, 0],
                [5, 0, 0, 0, 0],
            ],
            dtype=np.float64,
        )
    )
    item_to_idx = {50: 0, 40: 1, 30: 2, 20: 3, 10: 4}
    idx_to_item = {idx: product_id for product_id, idx in item_to_idx.items()}
    retriever = CandidateRetriever(matrix, item_to_idx, idx_to_item)
    assert retriever.retrieve([50], limit=2) == [(10, 5.0), (20, 5.0)]


def test_non_csr_matrix_raises_error(
    mappings: tuple[dict[int, int], dict[int, int]],
) -> None:
    with pytest.raises(TypeError, match="CSR"):
        CandidateRetriever(sp.csc_matrix(np.eye(5)), *mappings)


def test_non_square_matrix_raises_error(
    mappings: tuple[dict[int, int], dict[int, int]],
) -> None:
    with pytest.raises(ValueError, match="square"):
        CandidateRetriever(sp.csr_matrix(np.zeros((5, 4))), *mappings)


def test_mapping_size_must_match_matrix(matrix: sp.csr_matrix) -> None:
    with pytest.raises(ValueError, match="Mapping size"):
        CandidateRetriever(matrix, {101: 0}, {0: 101})


def test_mappings_must_be_inverse(matrix: sp.csr_matrix) -> None:
    item_to_idx = {101: 0, 205: 1, 309: 2, 412: 3, 518: 4}
    idx_to_item = {0: 101, 1: 205, 2: 309, 3: 412, 4: 999}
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
    indices_path.write_text(
        json.dumps({"item_to_idx": item_to_idx, "idx_to_item": idx_to_item}),
        encoding="utf-8",
    )
    loaded = CandidateRetriever.from_artifacts(matrix_path, indices_path)
    assert loaded.retrieve([101, 205], limit=3) == [(309, 7.0), (412, 6.0), (518, 3.0)]


def test_from_artifacts_raises_for_missing_matrix(tmp_path) -> None:
    indices_path = tmp_path / "item_indices.json"
    indices_path.write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="Matrix file not found"):
        CandidateRetriever.from_artifacts(tmp_path / "missing.npz", indices_path)


def test_from_artifacts_raises_for_missing_mappings(
    tmp_path,
    matrix: sp.csr_matrix,
) -> None:
    matrix_path = tmp_path / "matrix.npz"
    sp.save_npz(matrix_path, matrix)
    with pytest.raises(FileNotFoundError, match="Index mapping file not found"):
        CandidateRetriever.from_artifacts(matrix_path, tmp_path / "missing.json")
