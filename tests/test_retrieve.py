"""Dense search ranks by dot product and breaks ties by chunk_id.

The toy vectors are 2-dimensional and unit length, like the index's rows.
Their ids are chosen so that row order, alphabetical order and score order
all differ, so a test can't pass by returning the rows as stored or sorted
by name alone.
"""

import numpy as np
import pytest

from app.config import get_settings
from app.index import CORPUS_DIR, INDEX_DIR, LoadedIndex, load_index
from app.retrieve import dense_search, rank, retrieve, rrf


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


# --- rank ---------------------------------------------------------------------


def test_rank_orders_by_score_then_chunk_id() -> None:
    scores = np.array([1.0, 3.0, 1.0])

    assert rank(scores, ["b", "z", "a"], k=3) == ["z", "a", "b"]


# --- rrf ----------------------------------------------------------------------


def test_a_chunk_in_both_lists_outranks_one_ranked_first_in_one_list() -> None:
    # "both" is second in each list: 1/62 + 1/62 = 0.0323. Each list's
    # winner appears once: 1/61 = 0.0164.
    fused = rrf([["dense_top", "both"], ["bm25_top", "both"]], rrf_k=60, k=3)

    assert fused[0] == "both"


def test_a_chunk_in_only_one_list_is_still_returned() -> None:
    fused = rrf([["shared", "dense_only"], ["shared"]], rrf_k=60, k=5)

    assert fused == ["shared", "dense_only"]


def test_equal_fused_scores_are_ordered_by_chunk_id() -> None:
    # First in one list each: both score exactly 1/61.
    assert rrf([["zeta"], ["alpha"]], rrf_k=60, k=2) == ["alpha", "zeta"]


def test_ranks_count_from_one() -> None:
    """With rrf_k = 1, ranks from 1 give "p" (1st in one list) 1/2 and "a"
    (3rd in both) 1/4 + 1/4 = 1/2: a tie, so "a" comes first. Counting from 0
    would give "p" 1/1 and "a" 1/3 + 1/3, and "p" would win."""
    fused = rrf([["p", "f1", "a"], ["f2", "f3", "a"]], rrf_k=1, k=5)

    assert fused.index("a") < fused.index("p")


# --- retrieve, on the real index ------------------------------------------------

VIPER = "set-piece-playbook-2026-27#6.1"
QUESTION = "Which corner routine is VIPER?"


@pytest.fixture(scope="module")
def index() -> LoadedIndex:
    return load_index(INDEX_DIR, CORPUS_DIR, get_settings())


def vector_of(index: LoadedIndex, chunk_id: str) -> np.ndarray:
    """A real vector from the index, standing in for a recorded query."""
    return index.embeddings[index.chunk_ids.index(chunk_id)]


def test_no_vector_means_keyword_only(index: LoadedIndex) -> None:
    found = retrieve(QUESTION, None, index, get_settings())

    assert found.mode == "keyword_only"
    assert found.chunk_ids[0] == VIPER
    assert len(found.chunk_ids) == get_settings().top_k


def test_a_vector_means_hybrid(index: LoadedIndex) -> None:
    found = retrieve(QUESTION, vector_of(index, VIPER), index, get_settings())

    assert found.mode == "hybrid"
    assert found.chunk_ids[0] == VIPER
    assert len(found.chunk_ids) == get_settings().top_k


def test_hybrid_uses_the_dense_ranking(index: LoadedIndex) -> None:
    """ "???" has no words, so BM25 ranks nothing useful; only dense search
    can put VIPER's chunk in the result."""
    hybrid = retrieve("???", vector_of(index, VIPER), index, get_settings())
    keyword = retrieve("???", None, index, get_settings())

    assert VIPER in hybrid.chunk_ids
    assert VIPER not in keyword.chunk_ids


def test_never_more_than_top_k(index: LoadedIndex) -> None:
    settings = get_settings().model_copy(update={"top_k": 3})

    assert len(retrieve(QUESTION, vector_of(index, VIPER), index, settings).chunk_ids) == 3
    assert len(retrieve(QUESTION, None, index, settings).chunk_ids) == 3


def test_the_same_question_twice_returns_the_same_chunks(index: LoadedIndex) -> None:
    """CLAUDE.md's determinism rule. Replay depends on it."""
    vector = vector_of(index, VIPER)

    first = retrieve(QUESTION, vector, index, get_settings())
    second = retrieve(QUESTION, vector, index, get_settings())

    assert first == second
