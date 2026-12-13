"""Reproducible micro-benchmark for Top-K selection strategies.

Compares the project's TopKHeapSelector with sorted() and heapq.nlargest().
This measures candidate selection only, not the full recommendation pipeline.
"""

from __future__ import annotations

import argparse
import heapq
import random
import statistics
import time
from pathlib import Path

from src.core.heap_selector import TopKHeapSelector


def _make_candidates(size: int, seed: int) -> list[tuple[int, float]]:
    """Create a deterministic candidate pool with unique random scores."""
    rng = random.Random(seed)
    return [(item_id, rng.random()) for item_id in range(size)]


def _heap_top_k(
    candidates: list[tuple[int, float]], k: int
) -> list[tuple[int, float]]:
    selector = TopKHeapSelector(k=k)
    for item_id, score in candidates:
        selector.push(item_id, score)
    return selector.get_top_k()


def _sort_top_k(
    candidates: list[tuple[int, float]], k: int
) -> list[tuple[int, float]]:
    # Match the project's tie-break: higher score first, then lower item_id.
    return sorted(candidates, key=lambda item: (-item[1], item[0]))[:k]


def _stdlib_heap_top_k(
    candidates: list[tuple[int, float]], k: int
) -> list[tuple[int, float]]:
    return heapq.nlargest(k, candidates, key=lambda item: (item[1], -item[0]))


def _check_tie_breaking() -> None:
    """Verify that all implementations prefer lower IDs on equal scores."""
    tied = [(8, 1.0), (5, 1.0), (2, 1.0), (9, 0.5)]
    expected = [(2, 1.0), (5, 1.0)]
    for name, function in (
        ("custom heap", _heap_top_k),
        ("sorted()", _sort_top_k),
        ("heapq.nlargest", _stdlib_heap_top_k),
    ):
        if function(tied, 2) != expected:
            raise AssertionError(f"{name} does not follow the expected tie-break")


def _measure_ms(function, candidates, k: int, repeats: int) -> float:
    """Return median elapsed milliseconds after one warm-up run."""
    function(candidates, k)
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function(candidates, k)
        samples.append((time.perf_counter() - start) * 1_000.0)
    return statistics.median(samples)


def benchmark_heap_vs_sort(
    m_sizes: list[int] | None = None,
    k: int = 10,
    repeats: int = 7,
    seed: int = 42,
) -> list[dict[str, float | int]]:
    """Compare three Top-K implementations and verify identical results."""
    if m_sizes is None:
        m_sizes = [100, 500, 1_000, 5_000, 10_000, 50_000, 100_000]
    if k <= 0:
        raise ValueError("k must be positive")
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    if not m_sizes or any(size <= 0 for size in m_sizes):
        raise ValueError("m_sizes must contain positive candidate-pool sizes")

    _check_tie_breaking()
    results: list[dict[str, float | int]] = []
    print(f"Top-K benchmark: k={k}, repeats={repeats}, seed={seed}")
    print("M        custom heap   sorted()     heapq.nlargest")

    for size in m_sizes:
        candidates = _make_candidates(size, seed + size)
        effective_k = min(k, size)
        expected = _sort_top_k(candidates, effective_k)
        heap_result = _heap_top_k(candidates, effective_k)
        stdlib_result = _stdlib_heap_top_k(candidates, effective_k)

        if heap_result != expected:
            raise AssertionError(f"Custom heap differs from sorted() for M={size}")
        if stdlib_result != expected:
            raise AssertionError(f"heapq.nlargest differs from sorted() for M={size}")

        heap_ms = _measure_ms(_heap_top_k, candidates, effective_k, repeats)
        sort_ms = _measure_ms(_sort_top_k, candidates, effective_k, repeats)
        nlargest_ms = _measure_ms(
            _stdlib_heap_top_k, candidates, effective_k, repeats
        )
        row: dict[str, float | int] = {
            "M": size,
            "custom_heap_ms": heap_ms,
            "sorted_ms": sort_ms,
            "heapq_nlargest_ms": nlargest_ms,
        }
        results.append(row)
        print(
            f"{size:<8} {heap_ms:>10.3f} ms {sort_ms:>10.3f} ms "
            f"{nlargest_ms:>10.3f} ms"
        )

    return results


def save_plot(results: list[dict[str, float | int]], output_path: Path) -> None:
    """Save a plot if matplotlib is installed; plotting is optional."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipping plot generation.")
        return

    sizes = [int(row["M"]) for row in results]
    plt.figure(figsize=(9, 5))
    plt.plot(
        sizes,
        [float(row["custom_heap_ms"]) for row in results],
        "o-",
        label="Custom heap",
    )
    plt.plot(
        sizes,
        [float(row["sorted_ms"]) for row in results],
        "s-",
        label="sorted()",
    )
    plt.plot(
        sizes,
        [float(row["heapq_nlargest_ms"]) for row in results],
        "^-",
        label="heapq.nlargest",
    )
    plt.xlabel("Candidate pool size (M)")
    plt.ylabel("Median selection time (ms)")
    plt.title("Top-K selection micro-benchmark")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close()
    print(f"Plot saved to: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, default=Path("benchmarks/heap_vs_sort.png")
    )
    args = parser.parse_args()

    results = benchmark_heap_vs_sort(
        k=args.k, repeats=args.repeats, seed=args.seed
    )
    save_plot(results, args.output)


if __name__ == "__main__":
    main()
