"""The eval itself: its arithmetic, its recording, and that results.md is current.

The metrics are checked on a hand-built example. The Voyage reply used for
the recorder is the first vector of the real U08 fixture, cut down to one row
because a question is embedded on its own.
"""

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from app.config import get_settings
from app.embed import embed
from eval.run_eval import (
    DATASET,
    RESULTS,
    RankedCase,
    RunFailed,
    gold_found,
    load_jsonl,
    reciprocal_rank,
    record_cases,
    replay_results,
    replay_transport,
    summarise_retrieval,
)

# --- the metrics ----------------------------------------------------------------


def test_gold_found_counts_gold_sections_in_the_ranking() -> None:
    assert gold_found(["a", "b", "c"], ["b"]) == 1
    assert gold_found(["a", "b", "c"], ["z"]) == 0


@pytest.mark.parametrize(
    ("ranked", "expected"),
    [
        (["gold", "x", "y"], 1.0),
        (["x", "gold", "y"], 0.5),
        (["x", "y", "z", "w", "gold"], 0.2),
        (["x", "y", "z"], 0.0),
    ],
)
def test_reciprocal_rank_is_one_over_the_position(ranked: list[str], expected: float) -> None:
    assert reciprocal_rank(ranked, ["gold"]) == expected


def test_summary_on_a_hand_built_example() -> None:
    """Three questions. For "dense" the gold section is 1st, 2nd and missing:
    recall 2 of 3, MRR (1 + 1/2 + 0) / 3 = 0.5. For "bm25" it is 1st every
    time, so mixing the two retrievers up changes both numbers."""
    cases = [
        RankedCase("q1", ("a",), {"dense": ("a", "b"), "bm25": ("a", "b")}),
        RankedCase("q2", ("a",), {"dense": ("b", "a"), "bm25": ("a", "b")}),
        RankedCase("q3", ("a",), {"dense": ("b", "c"), "bm25": ("a", "b")}),
    ]

    assert summarise_retrieval(cases, "dense") == (2, 3, 0.5)
    assert summarise_retrieval(cases, "bm25") == (3, 3, 1.0)


# --- record and replay ------------------------------------------------------------

FIXTURE = Path(__file__).parent / "fixtures" / "voyage_embeddings_two_documents.json"
REPLY = json.loads(FIXTURE.read_bytes())
REPLY["data"] = REPLY["data"][:1]
CASES = [{"id": "q1", "question": "When do players report?"}]


def record(status: int = 200) -> list[dict[str, object]]:
    def open_transport() -> httpx.MockTransport:
        return httpx.MockTransport(lambda request: httpx.Response(status, json=REPLY))

    return asyncio.run(record_cases(CASES, open_transport, "2026-12-26T00:00:00+00:00"))


def ask(question: str, recorded: list[dict[str, object]]) -> object:
    return asyncio.run(embed([question], "query", "q1", transport=replay_transport(recorded)))


def test_a_recorded_question_replays_its_own_reply() -> None:
    lines = record()

    assert [line["case"] for line in lines] == ["q1"]
    assert ask("When do players report?", lines)[0].tolist() == pytest.approx(
        REPLY["data"][0]["embedding"]
    )


def test_a_changed_question_has_no_recording() -> None:
    with pytest.raises(RunFailed, match="No recording"):
        ask("When do players arrive?", record())


def test_a_failed_call_keeps_nothing() -> None:
    with pytest.raises(RunFailed, match="Nothing saved"):
        record(status=500)


def test_the_api_key_is_never_recorded() -> None:
    assert get_settings().voyage_api_key not in json.dumps(record())


# --- the committed results ----------------------------------------------------------


def test_committed_results_match_a_fresh_replay() -> None:
    """Fails when the index, a retriever, a label or a setting changed and
    `make eval` was not rerun."""
    assert len(load_jsonl(DATASET)) == 25
    assert RESULTS.read_text(encoding="utf-8") == replay_results(), "Run `make eval`, commit it."
