"""Micro-benchmark for Top-K candidate selection (not the full recommender)."""

import argparse
import heapq
import random
import statistics
import time

import numpy as np

from src.core.heap_selector import TopKHeapSelector


def _heap(candidates: list[tuple[int, float]], k: int) -> list[tuple[int, float]]:
    selector = TopKHeapSelector(k)
    selector.update(candidates)
    return selector.get_top_k()


def _sorted(candidates: list[tuple[int, float]], k: int) -> list[tuple[int, float]]:
    return sorted(candidates, key=lambda item: (-item[1], item[0]))[:k]


def _numpy(candidates: list[tuple[int, float]], k: int) -> list[tuple[int, float]]:
    ids = np.asarray([item_id for item_id, _ in candidates], dtype=np.int64)
    scores = np.asarray([score for _, score in candidates], dtype=np.float64)
    if len(candidates) <= k:
        selected = np.arange(len(candidates))
    else:
        boundary = np.partition(scores, len(scores) - k)[len(scores) - k]
        above = np.flatnonzero(scores > boundary)
        tied = np.flatnonzero(scores == boundary)
        remaining = k - len(above)
        if remaining < len(tied):
            tied_selected = tied[np.argpartition(ids[tied], remaining - 1)[:remaining]]
            selected = np.concatenate((above, tied_selected))
        else:
            selected = np.concatenate((above, tied))
    order = np.lexsort((ids[selected], -scores[selected]))
    return [(int(ids[i]), float(scores[i])) for i in selected[order]]


def _nlargest(candidates: list[tuple[int, float]], k: int) -> list[tuple[int, float]]:
    return heapq.nlargest(k, candidates, key=lambda item: (item[1], -item[0]))


def _median_ms(function, candidates, k: int, repeats: int) -> float:
    function(candidates, k)
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function(candidates, k)
        samples.append((time.perf_counter() - start) * 1000)
    return statistics.median(samples)


def run_benchmark(
    sizes: list[int], k: int = 100, repeats: int = 5, seed: int = 42
) -> list[dict[str, float | int]]:
    if k <= 0 or repeats <= 0 or not sizes or any(size <= 0 for size in sizes):
        raise ValueError("k, repeats and all candidate sizes must be positive")

    methods = {
        "custom_heap": _heap,
        "numpy_partition": _numpy,
        "sorted": _sorted,
        "heapq_nlargest": _nlargest,
    }
    results = []
    for size in sizes:
        rng = random.Random(seed + size)
        candidates = [(i, rng.random()) for i in range(size)]
        effective_k = min(k, size)
        expected = _sorted(candidates, effective_k)

        for name, function in methods.items():
            if function(candidates, effective_k) != expected:
                raise AssertionError(f"{name} returned a different Top-K for M={size}")

        row: dict[str, float | int] = {"M": size}
        for name, function in methods.items():
            row[f"{name}_ms"] = _median_ms(function, candidates, effective_k, repeats)
        results.append(row)
        print(
            f"M={size:>8} " + " | ".join(f"{name}={row[f'{name}_ms']:.3f} ms" for name in methods)
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[100, 500, 1_000, 5_000, 10_000, 50_000]
    )
    args = parser.parse_args()
    run_benchmark(args.sizes, k=args.k, repeats=args.repeats, seed=args.seed)


if __name__ == "__main__":
    main()
