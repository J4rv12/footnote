"""The verifier: which replies are shown, which are refused, and why.

The chunks are the committed index's own. The replies are written for these
tests, except where a test says Claude wrote it (recorded in U16).
"""

import json
from pathlib import Path

import anthropic
import httpx2
import pytest

from app import llm
from app.index import INDEX_DIR
from app.schemas import Chunk, Citation, GroundedAnswer
from app.verify import Verdict, check_citations, normalise, verify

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


RECORDED = json.loads(
    (Path(__file__).parent / "fixtures" / "anthropic_answer_last_season.json").read_bytes()
)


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
    text = "".join(b["text"] for b in RECORDED["response"]["content"] if b["type"] == "text")
    answer = GroundedAnswer.model_validate_json(text)

    assert answer.citations
    assert check_citations(answer.citations, [BY_ID[i] for i in RECORDED["chunk_ids"]]) is None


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


# --- verify: answers that are shown ---------------------------------------------

GOOD = cite(FINES, "Late to training: £125")
OLD = cite(OLD_FINES, "Late to training: £75")
ANSWER = "It is £125, up from £75."


def reply(
    *citations: Citation, answerable: bool = True, answer: str | None = ANSWER
) -> GroundedAnswer:
    return GroundedAnswer(citations=list(citations), answerable=answerable, answer=answer)


def test_each_citation_gets_its_own_flag_in_claudes_order() -> None:
    verdict = verify(reply(OLD, GOOD), [FINES, OLD_FINES])

    assert (verdict.answer, verdict.reason) == (ANSWER, None)
    assert [(c.chunk_id, c.quote, c.superseded) for c in verdict.citations] == [
        (OLD.chunk_id, OLD.quote, True),
        (GOOD.chunk_id, GOOD.quote, False),
    ]


def test_the_flag_comes_from_the_chunk_not_from_its_id() -> None:
    """Invariant 7. A 2026-27 id on a chunk marked not current. Altered for this test."""
    replaced = FINES.model_copy(update={"is_current": False})

    (citation,) = verify(reply(GOOD), [replaced]).citations

    assert citation.superseded is True


async def test_a_question_about_last_season_ends_with_a_flagged_citation() -> None:
    """Claude's recorded reply, through the real call and the verifier."""
    transport = httpx2.MockTransport(lambda _: httpx2.Response(200, json=RECORDED["response"]))
    client = llm.get_client().with_options(
        http_client=anthropic.DefaultAsyncHttpxClient(transport=transport)
    )
    chunks = [BY_ID[i] for i in RECORDED["chunk_ids"]]

    generation = await llm.generate_answer(
        RECORDED["question"], chunks, "req-1", client=client, ledger=llm.SpendLedger(1.0)
    )
    assert generation.answer is not None
    verdict = verify(generation.answer, chunks)

    assert verdict.reason is None
    assert verdict.answer is not None and "3 hours 15 minutes" in verdict.answer
    assert [(c.chunk_id, c.superseded) for c in verdict.citations] == [
        ("matchday-ops-2025-26#1.1", True)
    ]


# --- verify: refusals -----------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        pytest.param(reply(answerable=False, answer=None), "not_in_documents", id="refusal"),
        pytest.param(
            reply(GOOD, answerable=False, answer="Not covered, but most clubs fine players."),
            "not_in_documents",
            id="refusal-with-extras",
        ),
        pytest.param(reply(GOOD, answer=None), "empty_answer", id="null-answer"),
        pytest.param(reply(GOOD, answer=" \n"), "empty_answer", id="blank-answer"),
        pytest.param(reply(answer=None), "empty_answer", id="null-and-uncited"),
        pytest.param(reply(), "uncited_answer", id="uncited"),
        pytest.param(
            reply(GOOD, cite(FINES, "Late to training: free")), "citation_not_found", id="bad-quote"
        ),
        pytest.param(
            reply(cite(TRAVEL, "Journeys under 200 miles are by coach.")),
            "citation_not_retrieved",
            id="not-retrieved",
        ),
    ],
)
def test_a_refusal_has_a_reason_and_nothing_claude_wrote(
    answer: GroundedAnswer, reason: str
) -> None:
    assert verify(answer, [FINES, OLD_FINES]) == Verdict(answer=None, citations=(), reason=reason)
