"""Find the chunks most likely to answer a question.

Dense search ranks chunks by meaning (U11), BM25 by shared words (U12).
`retrieve` runs both and fuses their rankings with RRF (U13). This module
never imports `llm.py` (CLAUDE.md section 6): retrieval and generation stay
separate. It does no I/O and logs nothing: the embedding call happens
before it, and `/ask` logs the outcome.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from app.bm25 import bm25_scores
from app.config import Settings
from app.index import LoadedIndex


def rank(scores: np.ndarray, chunk_ids: Sequence[str], k: int) -> list[str]:
    """Return the ids of the `k` highest-scoring chunks, best first.

    `scores[i]` is the score of `chunk_ids[i]`. Equal scores are ordered by
    `chunk_id`, ascending. This is the one tie rule for dense search, BM25
    and fusion (CLAUDE.md: "ties break by chunk_id"), so the same question on
    the same index always returns the same ids in the same order. Replay
    depends on that.

    If `k` is larger than the number of chunks, every chunk is returned.
    """
    sorted_list = sorted(zip(-scores, chunk_ids, strict=True))
    _, ids = zip(*sorted_list, strict=True)

    return list(ids[:k])


def dense_search(
    query: np.ndarray,
    embeddings: np.ndarray,
    chunk_ids: Sequence[str],
    k: int,
) -> list[str]:
    """Return the ids of the `k` chunks whose vectors best match `query`, best first.

    `query` has shape (dimension,), and `embeddings` has shape (n, dimension).
    Row i of `embeddings` is the vector for `chunk_ids[i]`. A chunk's score is
    the dot product of its row with `query`. That equals cosine similarity
    because every row has length 1: Voyage returns unit vectors, and
    tests/test_retrieve.py checks this against the committed index. The
    query's length does not matter, because it scales every score by the
    same amount and leaves the order unchanged. So nothing here normalises.

    Ordered by `rank`: highest score first, ties by `chunk_id`. Exact ties
    are rare here, because distinct texts get distinct vectors; since the
    chunker drops identical old-edition copies, the index has no duplicate
    texts at all. Returns ids, not scores: fusion uses ranks only.

    Does not check its inputs. Real data cannot produce a bad one: the
    manifest check at startup and `embed()` both pin the dimension, and `k`
    comes from config. If a dimension did differ, numpy would raise
    ValueError.

    `embeddings` is read-only (`LoadedIndex`), so nothing here may write to it.
    """
    scores = np.dot(embeddings, query)

    return rank(scores, chunk_ids, k)


def rrf(rankings: Sequence[Sequence[str]], rrf_k: int, k: int) -> list[str]:
    """Fuse ranked lists of chunk ids into one; return the top `k` ids.

    A chunk scores `1 / (rrf_k + rank)` in every list it appears in, where
    rank counts from 1, and its fused score is the sum. A chunk missing from
    a list gets nothing from that list. The fused scores are ordered by
    `rank`, so ties go by `chunk_id`.

    With `rrf_k = 60`: first place in one list is worth 1/61 = 0.0164, and
    tenth place in both lists is worth 2/70 = 0.0286. Agreement between the
    two retrievers beats a lone first place.

    Uses ranks only, never the retrievers' scores: a cosine similarity of 0.6
    and a BM25 score of 7.7 are on scales that can't be added.
    """
    total: dict[str, float] = {}

    for rank_list in rankings:
        for i, chunk_id in enumerate(rank_list, start=1):
            total[chunk_id] = total.get(chunk_id, 0.0) + 1 / (rrf_k + i)

    return rank(np.array(list(total.values())), list(total), k)


@dataclass(frozen=True)
class Retrieval:
    """What `retrieve` found: chunk ids, best first, and how it found them.

    `mode` is "keyword_only" when there was no question vector (Voyage
    failed), so `/ask` can tag the response (invariant 5).
    """

    chunk_ids: tuple[str, ...]
    mode: Literal["hybrid", "keyword_only"]


def retrieve(
    question: str,
    query_vector: np.ndarray | None,
    index: LoadedIndex,
    settings: Settings,
) -> Retrieval:
    """Return the `settings.top_k` chunks most likely to answer `question`.

    hybrid        `query_vector` is the question's embedding. Dense search
                  and BM25 each rank their top `settings.candidate_k`, and
                  `rrf` fuses the two lists into the top `top_k`.
    keyword_only  `query_vector` is None, because `embed()` failed and
                  logged why. BM25's top `top_k`, with no fusion: fusing one
                  list gives the same order.

    BM25 uses `settings.bm25_k1` and `settings.bm25_b`.

    Not handled: a question with no word from the handbook ("???") scores 0
    on every chunk, so BM25's list is just the first chunk ids in
    alphabetical order. Claude then gets unrelated passages and should
    refuse.

    Never raises on real data: the index is checked at load, and the vector
    comes from `embed()`, which checks its dimension.
    """
    scores_bm25 = bm25_scores(question, index.bm25, settings.bm25_k1, settings.bm25_b)

    if query_vector is None:
        return Retrieval(tuple(rank(scores_bm25, index.chunk_ids, settings.top_k)), "keyword_only")

    dense = dense_search(query_vector, index.embeddings, index.chunk_ids, settings.candidate_k)
    bm25 = rank(scores_bm25, index.chunk_ids, settings.candidate_k)

    return Retrieval(tuple(rrf([dense, bm25], settings.rrf_k, settings.top_k)), "hybrid")
