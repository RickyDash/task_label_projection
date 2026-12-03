"""Nearest-neighbor voting on fixed embeddings without the optional FAISS backend."""

import numpy as np


def l2_sim(a, b):
    return -np.linalg.norm(a - b, axis=1)


def get_similar_vectors(vector, ref, top_k=10):
    sims = l2_sim(vector, ref)
    top_k_idx = np.argsort(sims)[::-1][:top_k]
    return top_k_idx, sims[top_k_idx]


def predict_knn_labels(reference_X, reference_labels, query_X, n_neighbors=10):
    """Use the same neighbor count for every query, preserving existing vote ties.

    ``reference_labels`` is a pandas Series aligned positionally with the rows of
    ``reference_X``. If fewer reference cells exist, the slice uses all of them.
    Embeddings and labels are consumed as supplied; no model is fitted here.
    """
    predictions = []
    for query in query_X:
        indices, _ = get_similar_vectors(
            query[np.newaxis, ...], reference_X, n_neighbors
        )
        votes = reference_labels.iloc[indices].value_counts()
        predictions.append(votes.index[0])
    return predictions
