"""Keyword search: BM25, written here rather than taken from `rank-bm25`.

Dense search misses exact terms: a codename (VIPER), a fine (£125), a
section number. BM25 finds them because it matches words, not meaning.

For a query and one chunk, the score adds up one term per distinct query word:

    idf(w) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / avg_length))

    tf          how often w appears in this chunk
    length      this chunk's token count; avg_length the mean over all chunks
    idf(w)      ln(1 + (N - n + 0.5) / (n + 0.5)), where N is the number of
                chunks and n the number that contain w

Three ideas, one per part:
    idf         a rare word counts more. VIPER is in 1 chunk of 130, "the" in 129.
    k1          a word repeated ten times doesn't score ten times as much; the
                tf part levels off as tf grows.
    b           a long chunk is penalised, because it contains more words by
                chance.

Why this idf and not the textbook ln((N - n + 0.5) / (n + 0.5)): that one goes
negative for a word in more than half the chunks. On the handbook that is 13
words, among them "players", "not" and "for". A question containing one
would then *lower* the score of every chunk that mentions it. The `1 +` keeps
every idf positive. Lucene uses the same form.

The statistics are counted from the chunks when the index loads, not
committed as a file: they depend only on `chunks.jsonl`, which the manifest's
receipt already pins, and counting the handbook's 130 chunks takes about 2 ms.
"""

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def tokenize(text: str) -> list[str]:
    """Lowercase `text` and split it on every character that isn't a-z or 0-9.

    "Post-match: £125 fine, VIPER!" -> ["post", "match", "125", "fine", "viper"]

    The handbook's only non-ASCII characters are "£" and "°", neither a
    letter, so a-z covers every word in it.

    Questions and chunks must go through this same function, or a word in one
    never matches the same word in the other.
    """
    return re.findall(r"[a-z0-9]+", text.lower())


@dataclass(frozen=True)
class BM25Stats:
    """The counts BM25 needs, one entry per chunk, in the order given to `build_stats`.

    `term_counts[i]` maps each token of chunk i to how often it appears there.
    `doc_freq` maps each token to the number of chunks that contain it.
    `lengths[i]` is chunk i's token count; `avg_length` their mean.
    """

    term_counts: tuple[Counter[str], ...]
    doc_freq: dict[str, int]
    lengths: tuple[int, ...]
    avg_length: float


def build_stats(texts: Sequence[str]) -> BM25Stats:
    """Count what `bm25_scores` needs from `texts`, one text per chunk.

    The caller decides what text a chunk contributes; U13 passes title and
    text, as the embeddings do, so the title "Corner codenames" counts.

    An empty `texts` raises ZeroDivisionError on the average. Real data can't
    reach that: `load_index` only accepts the chunks the receipt pins.
    """
    counts = tuple(Counter(tokenize(text)) for text in texts)
    doc_freq = Counter(token for counter in counts for token in counter)
    lengths = tuple(counter.total() for counter in counts)
    avg_len = sum(lengths) / len(lengths)

    return BM25Stats(term_counts=counts, doc_freq=doc_freq, lengths=lengths, avg_length=avg_len)


def bm25_scores(query: str, stats: BM25Stats, k1: float, b: float) -> np.ndarray:
    """Score every chunk against `query`; return a float array, one score per chunk.

    Element i is chunk i's score, in the order `build_stats` received them, so
    it lines up with `chunk_ids` the same way a row of the embeddings does.
    Higher is better. Ranking them is the caller's job (U13).

    Each distinct query word counts once: "fine fine" scores as "fine".

    No special cases, because the formula already handles them:
        a word in no chunk      tf is 0 in every chunk, so it adds 0
        a query with no words   ("???") every score is 0; U13's tie-break
                                by chunk_id then decides the order
    Both reach real data: a user can ask about anything, or type punctuation.

    `k1` and `b` come from config (`bm25_k1`, `bm25_b`).
    """
    N = len(stats.lengths)
    scores = np.zeros(N)

    for token in set(tokenize(query)):
        n = stats.doc_freq.get(token, 0)
        idf = math.log(1 + (N - n + 0.5) / (n + 0.5))

        for i, stat in enumerate(stats.term_counts):
            tf = stat[token]
            scores[i] += (
                idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * stats.lengths[i] / stats.avg_length))
            )

    return scores
