
"""Candidate retrieval for basket completion using item-item co-occurrence."""

import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp


class CandidateRetriever:
    """Generates top-N recommendation candidates from a basket."""

    def __init__(
        self,
        cooccurrence_matrix: sp.csr_matrix,
        item_to_idx: dict[int, int],
        idx_to_item: dict[int, int],
    ) -> None:
        """Initializes the retriever and validates matrix index mappings."""
        if not sp.isspmatrix_csr(cooccurrence_matrix):
            raise TypeError("cooccurrence_matrix must be a CSR matrix")

        if cooccurrence_matrix.shape[0] != cooccurrence_matrix.shape[1]:
            raise ValueError("Co-occurrence matrix must be square")

        self._matrix = cooccurrence_matrix
        self._item_to_idx = {
            int(product_id): int(matrix_idx)
            for product_id, matrix_idx in item_to_idx.items()
        }
        self._idx_to_item = {
            int(matrix_idx): int(product_id)
            for matrix_idx, product_id in idx_to_item.items()
        }

        self._validate_mappings()
        self._product_ids_by_idx = np.fromiter(
            (self._idx_to_item[index] for index in range(self._matrix.shape[0])),
            dtype=np.int64,
            count=self._matrix.shape[0],
        )

    def _validate_mappings(self) -> None:
        """Checks mapping consistency and matrix dimensionality."""
        matrix_size = self._matrix.shape[0]

        if len(self._item_to_idx) != len(self._idx_to_item):
            raise ValueError("Index mappings have different sizes")

        if len(self._item_to_idx) != matrix_size:
            raise ValueError(
                "Mapping size does not match matrix dimensions: "
                f"{len(self._item_to_idx)} vs {matrix_size}"
            )

        expected_indices = set(range(matrix_size))

        if set(self._idx_to_item) != expected_indices:
            raise ValueError("Matrix indices must be contiguous and start at zero")

        for product_id, matrix_idx in self._item_to_idx.items():
            if self._idx_to_item.get(matrix_idx) != product_id:
                raise ValueError("Index mappings are not inverse to each other")

    @classmethod
    def from_artifacts(
        cls,
        matrix_path: Path | str = "data/processed/matrix.npz",
        indices_path: Path | str = "data/processed/item_indices.json",
    ) -> "CandidateRetriever":
        """Loads the co-occurrence matrix and index mappings from disk."""
        matrix_file = Path(matrix_path)
        indices_file = Path(indices_path)

        if not matrix_file.exists():
            raise FileNotFoundError(f"Matrix file not found: {matrix_file}")

        if not indices_file.exists():
            raise FileNotFoundError(f"Index mapping file not found: {indices_file}")

        matrix = sp.load_npz(matrix_file).tocsr()

        with indices_file.open("r", encoding="utf-8") as file:
            mappings = json.load(file)

        if not isinstance(mappings, dict):
            raise ValueError("Index mapping artifact must contain a JSON object")

        if "item_to_idx" not in mappings or "idx_to_item" not in mappings:
            raise ValueError("Index mapping artifact is missing required mappings")

        item_to_idx = {
            int(product_id): int(matrix_idx)
            for product_id, matrix_idx in mappings["item_to_idx"].items()
        }
        idx_to_item = {
            int(matrix_idx): int(product_id)
            for matrix_idx, product_id in mappings["idx_to_item"].items()
        }

        return cls(matrix, item_to_idx, idx_to_item)

    def retrieve(
        self,
        cart_product_ids: list[int],
        limit: int = 100,
    ) -> list[tuple[int, float]]:
        """Return top-N candidates ordered by score descending, then ID ascending."""
        if limit <= 0:
            raise ValueError(f"limit must be positive, got {limit}")

        valid_indices = [
            self._item_to_idx[product_id]
            for product_id in set(cart_product_ids)
            if product_id in self._item_to_idx
        ]
        if not valid_indices:
            return []

        scores = np.asarray(self._matrix[valid_indices].sum(axis=0)).ravel()
        scores[valid_indices] = 0

        candidate_indices = np.flatnonzero(scores > 0)
        candidate_count = candidate_indices.size
        if candidate_count == 0:
            return []

        candidate_scores = scores[candidate_indices]
        candidate_ids = self._product_ids_by_idx[candidate_indices]
        take = min(limit, candidate_count)

        if candidate_count > take:
            # Find the score boundary without sorting every candidate.
            boundary = np.partition(candidate_scores, candidate_count - take)[
                candidate_count - take
            ]
            above = candidate_scores > boundary
            above_indices = np.flatnonzero(above)
            tied_indices = np.flatnonzero(candidate_scores == boundary)
            remaining = take - above_indices.size

            if remaining < tied_indices.size:
                tied_ids = candidate_ids[tied_indices]
                chosen_ties = np.argpartition(tied_ids, remaining - 1)[:remaining]
                selected = np.concatenate(
                    (above_indices, tied_indices[chosen_ties])
                )
            else:
                selected = np.concatenate((above_indices, tied_indices))
        else:
            selected = np.arange(candidate_count)

        # Sort only the final Top-K; ties are resolved by ascending product ID.
        order = np.lexsort(
            (candidate_ids[selected], -candidate_scores[selected])
        )
        selected = selected[order]

        return [
            (int(candidate_ids[index]), float(candidate_scores[index]))
            for index in selected
        ]
