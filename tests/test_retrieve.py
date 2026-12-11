"""Dense search ranks by dot product and breaks ties by chunk_id.

The toy vectors are 2-dimensional and unit length, like the index's rows.
Their ids are chosen so that row order, alphabetical order and score order
all differ, so a test can't pass by returning the rows as stored or sorted
by name alone.
"""

import numpy as np

from app.index import INDEX_DIR
from app.retrieve import dense_search


def read_only(rows: list[list[float]]) -> np.ndarray:
    """Build a matrix that can't be written to, as `LoadedIndex` hands it over."""
    matrix = np.array(rows, dtype=np.float32)
    matrix.flags.writeable = False
    return matrix


# Rows x, z, y. Against QUERY they score 1.0, 3.0 and 2.6.
EMBEDDINGS = read_only([[0.0, 1.0], [1.0, 0.0], [0.6, 0.8]])
CHUNK_IDS = ["x", "z", "y"]
# Deliberately not unit length: the order must not depend on it.
QUERY = np.array([3.0, 1.0], dtype=np.float32)


def test_ranks_by_score_highest_first() -> None:
    assert dense_search(QUERY, EMBEDDINGS, CHUNK_IDS, k=2) == ["z", "y"]


def test_equal_scores_are_ordered_by_chunk_id() -> None:
    # "b" and "a" have the same vector, so they score exactly the same.
    # "b" is stored first; "a" must still come first.
    embeddings = read_only([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    query = np.array([1.0, 0.0], dtype=np.float32)

    assert dense_search(query, embeddings, ["b", "a", "c"], k=3) == ["a", "b", "c"]


def test_k_larger_than_the_corpus_returns_every_chunk() -> None:
    assert dense_search(QUERY, EMBEDDINGS, CHUNK_IDS, k=10) == ["z", "y", "x"]


def test_committed_embeddings_are_unit_length() -> None:
    """The assumption that lets `dense_search` skip normalising.

    Voyage returns unit vectors (norms 0.9999999 to 1.0000001, measured in
    U11). A model or provider that doesn't would make the dot product favour
    long vectors over close ones, and nothing else would notice.
    """
    norms = np.linalg.norm(np.load(INDEX_DIR / "embeddings.npy"), axis=1)

    assert np.allclose(norms, 1.0, atol=1e-5)
