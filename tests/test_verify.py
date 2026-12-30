"""The verifier: which quotes pass, which don't, and the reason each one gets.

The chunks are the committed index's own. The quotes are written for these
tests, except the first, which Claude wrote (recorded in U16).
"""

import json
from pathlib import Path

import pytest

from app.index import INDEX_DIR
from app.schemas import Chunk, Citation, GroundedAnswer
from app.verify import check_citations, normalise

BY_ID = {
    chunk.chunk_id: chunk
    for chunk in (
        Chunk.model_validate_json(line)
        for line in (INDEX_DIR / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    )
}
FINES = BY_ID["code-of-conduct-2026-27#5.1"]
OLD_FINES = BY_ID["code-of-conduct-2025-26#5.1"]
TRAVEL = BY_ID["away-travel-2026-27#1.1"]
EXPENSES = BY_ID["away-travel-2026-27#5.2"]


def cite(chunk: Chunk, quote: str) -> Citation:
    return Citation(quote=quote, chunk_id=chunk.chunk_id)


# --- normalise ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("  two\n\nlines\tand   gaps ", "two lines and gaps", id="whitespace"),
        pytest.param("“No comment” isn’t ‘rude’", "\"No comment\" isn't 'rude'", id="curly"),
        pytest.param("VIPER, 2–3 £125.", "VIPER, 2–3 £125.", id="nothing-else-changes"),
        pytest.param(" \n ", "", id="blank"),
    ],
)
def test_normalise(text: str, expected: str) -> None:
    assert normalise(text) == expected


# --- quotes that pass -----------------------------------------------------------


def test_the_quote_claude_wrote_passes() -> None:
    path = Path(__file__).parent / "fixtures" / "anthropic_answer_last_season.json"
    recorded = json.loads(path.read_bytes())
    text = "".join(b["text"] for b in recorded["response"]["content"] if b["type"] == "text")
    answer = GroundedAnswer.model_validate_json(text)

    assert answer.citations
    assert check_citations(answer.citations, [BY_ID[i] for i in recorded["chunk_ids"]]) is None


@pytest.mark.parametrize(
    "citation",
    [
        pytest.param(cite(FINES, "Late to training: £125"), id="verbatim"),
        pytest.param(
            cite(TRAVEL, "by chartered flight. The mode of travel is confirmed"),
            id="space-for-a-paragraph-break",
        ),
        pytest.param(
            cite(TRAVEL, "Journeys under 200 miles\n  are by coach."), id="extra-whitespace"
        ),
        pytest.param(cite(EXPENSES, "“only popping out”"), id="curly-quotes"),
    ],
)
def test_a_quote_from_the_chunk_it_names_passes(citation: Citation) -> None:
    assert check_citations([citation], [FINES, TRAVEL, EXPENSES]) is None


# --- quotes that don't ----------------------------------------------------------


@pytest.mark.parametrize(
    "quote",
    [
        pytest.param("late to training: £125", id="case"),
        pytest.param("Late to training: £126", id="wrong-number"),
        pytest.param("Late to training is £125", id="paraphrase"),
        pytest.param("Fines schedule", id="title"),
        pytest.param("", id="empty"),
        pytest.param(" \n ", id="blank"),
    ],
)
def test_words_that_are_not_in_the_chunk_are_not_found(quote: str) -> None:
    assert check_citations([cite(FINES, quote)], [FINES]) == "citation_not_found"


def test_a_real_quote_from_a_chunk_we_did_not_send_is_rejected() -> None:
    citation = cite(FINES, "Late to training: £125")

    assert check_citations([citation], [TRAVEL]) == "citation_not_retrieved"


def test_last_seasons_line_under_this_seasons_id_is_not_found() -> None:
    """Both editions were retrieved. Only the old one says £75."""
    assert "Late to training: £75" in OLD_FINES.text
    citation = cite(FINES, "Late to training: £75")

    assert check_citations([citation], [OLD_FINES, FINES]) == "citation_not_found"


def test_one_bad_citation_fails_the_answer_with_the_first_reason() -> None:
    good = cite(FINES, "Late to training: £125")
    not_found = cite(FINES, "Late to training: free")
    not_retrieved = cite(TRAVEL, "Journeys under 200 miles are by coach.")

    assert check_citations([good, not_found], [FINES]) == "citation_not_found"
    assert check_citations([good, not_retrieved, not_found], [FINES]) == "citation_not_retrieved"


def test_no_citations_is_not_this_functions_business() -> None:
    assert check_citations([], [FINES]) is None
