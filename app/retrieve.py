"""Find the chunks most likely to answer a question.

Dense search (U11) ranks chunks by meaning. U13 adds keyword search and
fuses the two lists. This module never imports `llm.py` (CLAUDE.md
section 6): retrieval and generation stay separate.
"""

from collections.abc import Sequence

import numpy as np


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

    Sorted by score, highest first. Equal scores are ordered by `chunk_id`,
    ascending, so the result does not depend on the row order of
    `chunks.jsonl`. On the handbook this guarantees determinism, not which
    edition wins: an unchanged rule's two editions get vectors about 1e-7
    apart, so their scores almost never tie exactly, and float noise picks
    which edition comes first. The same index and query always pick the same
    one.

    If `k` is larger than the number of chunks, every chunk is returned.
    Returns ids, not scores: fusion (U13) uses ranks only.

    Does not check its inputs. Real data cannot produce a bad one: the
    manifest check at startup and `embed()` both pin the dimension, and `k`
    comes from config. If a dimension did differ, numpy would raise
    ValueError.

    `embeddings` is read-only (`LoadedIndex`), so nothing here may write to it.
    """
    scores = np.dot(embeddings, query)
    sorted_list = sorted(zip(-scores, chunk_ids, strict=True))
    _, ids = zip(*sorted_list, strict=True)

    return list(ids[:k])
