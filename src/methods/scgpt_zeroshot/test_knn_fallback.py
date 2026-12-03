"""Check fixed-embedding voting without downloading or running the scGPT model."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

## VIASH START
meta = {"resources_dir": str(Path(__file__).parent)}
## VIASH END

sys.path.insert(0, meta["resources_dir"])
from knn_fallback import predict_knn_labels


def check_query_invariance(reference_X, labels, query_X, expected):
    original_reference = reference_X.copy()
    original_labels = labels.copy(deep=True)
    original_queries = query_X.copy()
    predictions = predict_knn_labels(reference_X, labels, query_X)
    assert predictions == expected, f"Incorrect fixed-ten-neighbor vote: {predictions}"

    n_queries = len(query_X)
    orders = [
        np.arange(n_queries)[::-1],
        np.roll(np.arange(n_queries), 3),
        np.random.default_rng(20261204).permutation(n_queries),
    ]
    for order in orders:
        reordered = predict_knn_labels(reference_X, labels, query_X[order])
        aligned = [None] * n_queries
        for cell_index, prediction in zip(order, reordered):
            aligned[cell_index] = prediction
        assert aligned == expected, f"Query order changed predictions: {aligned}"

    for chunk_size in (1, 2, 5, n_queries + 1):
        chunked = []
        for start in range(0, n_queries, chunk_size):
            chunked.extend(
                predict_knn_labels(
                    reference_X, labels, query_X[start : start + chunk_size]
                )
            )
        assert chunked == expected, f"Chunk size {chunk_size} changed predictions"

    assert predict_knn_labels(reference_X, labels, query_X[:0]) == []
    np.testing.assert_array_equal(reference_X, original_reference)
    pd.testing.assert_series_equal(labels, original_labels)
    np.testing.assert_array_equal(query_X, original_queries)


# All twelve identical queries have ten unique nearest rows: one A and nine B.
# The original row-index loop uses 0, 1, 2, ... neighbors and cannot pass this.
reference_X = np.arange(20, dtype=float).reshape(-1, 1)
label_values = ["A"] + ["B"] * 9 + ["A"] * 10
labels = pd.Series(
    pd.Categorical(label_values, categories=["A", "B"]),
    index=[f"reference_{i}" for i in range(20)],
)
query_X = np.full((12, 1), 0.1)
check_query_invariance(reference_X, labels, query_X, ["B"] * 12)
print(">> Constant ten-neighbor vote and query invariance passed", flush=True)

# Ordinary object labels and unused categorical levels must describe the same
# observed vote. Integer cell IDs are identifiers, not positional row numbers.
object_labels = pd.Series(label_values, index=np.arange(100, 120), dtype=object)
check_query_invariance(reference_X, object_labels, query_X, ["B"] * 12)
unused_labels = pd.Series(
    pd.Categorical(label_values, categories=["unused", "B", "A"], ordered=True),
    index=object_labels.index,
)
check_query_invariance(reference_X, unused_labels, query_X, ["B"] * 12)
print(">> Object/categorical labels and positional lookup passed", flush=True)

# Distinct well-separated clusters require different labels, so reordering must
# preserve the association with each query rather than just a constant output.
reference_X = np.concatenate([np.arange(12) + 100 * c for c in range(3)])
reference_X = np.column_stack([reference_X, np.zeros(len(reference_X))]).astype(float)
labels = pd.Series(pd.Categorical(["A"] * 12 + ["B"] * 12 + ["C"] * 12))
positions = [
    0.1, 100.2, 200.3, 101.3, 201.4, 1.5, 204.6, 6.6,
    106.7, 202.8, 2.9, 102.9, 10.2, 110.2, 210.2,
]
query_X = np.column_stack([positions, np.zeros(len(positions))])
expected = [
    "A", "B", "C", "B", "C", "A", "C", "A",
    "B", "C", "A", "B", "A", "B", "C",
]
check_query_invariance(reference_X, labels, query_X, expected)
print(">> Distinct-cluster query associations passed", flush=True)

# Literal text is preserved, including strings that sometimes denote missing
# annotations. Each query's ten closest references share its exact string.
literals = ["nan", "None", "NA", "unknown", "", " "]
reference_X = np.concatenate(
    [np.arange(12) + 100 * c for c in range(len(literals))]
)[:, None].astype(float)
labels = pd.Series(
    pd.Categorical(
        [label for label in literals for _ in range(12)],
        categories=["unused"] + list(reversed(literals)),
    )
)
query_X = (100 * np.arange(len(literals), dtype=float) + 0.1)[:, None]
check_query_invariance(reference_X, labels, query_X, literals)
print(">> Literal labels preserved", flush=True)

# Existing slicing semantics use every reference when fewer than ten exist.
reference_X = np.array([[0.0], [10.0], [20.0]])
labels = pd.Series(["A", "B", "B"])
assert predict_knn_labels(reference_X, labels, np.array([[0.1], [20.1]])) == ["B", "B"]
print(">> Fewer-than-ten references passed", flush=True)

# Preserve pandas voting ties: categorical order resolves the equal counts.
reference_X = np.arange(10, dtype=float).reshape(-1, 1)
labels = pd.Series(
    pd.Categorical(["A"] * 5 + ["B"] * 5, categories=["B", "A"])
)
assert predict_knn_labels(reference_X, labels, np.array([[0.1]])) == ["B"]
print(">> Existing categorical vote tie convention preserved", flush=True)

print(">> scGPT fallback regression checks passed (no model inference)", flush=True)
