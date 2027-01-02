"""BM25: the tokeniser, a hand-computed score, and a codename on the real handbook."""

import numpy as np
import pytest

from app.bm25 import bm25_scores, build_stats, tokenize
from app.index import INDEX_DIR
from app.schemas import Chunk

K1, B = 1.5, 0.75

# Three chunks, lengths 2, 4 and 4, so avg_length is 10/3.
TOY = ["viper corner", "short corner corner routine", "fines for late arrival"]


def test_tokenize_lowercases_and_splits_on_non_alphanumerics() -> None:
    assert tokenize("Post-match: £125 fine, VIPER!") == ["post", "match", "125", "fine", "viper"]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        # idf(corner) = ln(1 + (3 - 2 + 0.5) / (2 + 0.5)) = ln(1.6)    = 0.470004
        # idf(viper)  = ln(1 + (3 - 1 + 0.5) / (1 + 0.5)) = ln(8 / 3)  = 0.980829
        #
        # Chunk 0, length 2: 1 - b + b * 2 / (10/3) = 0.70, times k1 = 1.05
        #   corner, tf 1: 0.470004 * 1 * 2.5 / (1 + 1.05) = 0.573175
        #   viper,  tf 1: 0.980829 * 1 * 2.5 / (1 + 1.05) = 1.196133
        # Chunk 1, length 4: 1 - b + b * 4 / (10/3) = 1.15, times k1 = 1.725
        #   corner, tf 2: 0.470004 * 2 * 2.5 / (2 + 1.725) = 0.630877
        # Chunk 2 has neither word.
        ("viper corner", [1.769308, 0.630877, 0.0]),
        # Chunk 1 says "corner" twice and still wins by only 10%, not 2x:
        # repeats level off (k1), and chunk 1 is twice as long (b).
        ("corner", [0.573175, 0.630877, 0.0]),
    ],
)
def test_scores_match_hand_computed_values(query: str, expected: list[float]) -> None:
    scores = bm25_scores(query, build_stats(TOY), k1=K1, b=B)

    assert scores == pytest.approx(expected, abs=5e-5)


def test_a_repeated_query_word_counts_once() -> None:
    stats = build_stats(TOY)

    assert np.array_equal(
        bm25_scores("corner corner", stats, k1=K1, b=B),
        bm25_scores("corner", stats, k1=K1, b=B),
    )


@pytest.mark.parametrize("query", ["???", "zebra crossing"])
def test_a_query_with_no_known_words_scores_zero_everywhere(query: str) -> None:
    scores = bm25_scores(query, build_stats(TOY), k1=K1, b=B)

    assert scores.tolist() == [0.0, 0.0, 0.0]


def test_a_codename_ranks_its_chunk_first_on_the_handbook() -> None:
    """VIPER appears in one chunk of 130. Dense search can miss a made-up
    word like this; BM25 must not. Title and text, as U13 will pass them.

    The codename is the whole question: with "corner routine" in it, this
    passed even when VIPER was not in the handbook."""
    lines = (INDEX_DIR / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    chunks = [Chunk.model_validate_json(line) for line in lines]
    stats = build_stats([f"{c.title}\n\n{c.text}" for c in chunks])

    scores = bm25_scores("VIPER", stats, k1=K1, b=B)

    best, runner_up = np.argsort(scores)[::-1][:2]
    assert chunks[best].chunk_id == "set-piece-playbook-2026-27#6.1"
    assert scores[best] > scores[runner_up]
