"""Decide whether Claude's reply may be shown. Invariants 1, 2 and 7.

`check_citations` asks if every quote is real. `verify` turns that into the
verdict `/ask` acts on: an answer with flagged citations, or a refusal.

Code, not a model: "are these words in that section?" has one right answer, and
it comes out the same every time. An LLM judge would give an opinion.

What this can't catch: a real quote under an answer that says something else.
The verifier proves the line exists, not that the answer follows from it. The
eval's human marks measure that.

Pure: no I/O, no config, no logging. `/ask` logs the outcome.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from app.schemas import Chunk, Citation, GroundedAnswer, VerifiedCitation

CitationFailure = Literal["citation_not_found", "citation_not_retrieved"]
RefusalReason = Literal["not_in_documents", "empty_answer", "uncited_answer"] | CitationFailure


@dataclass(frozen=True)
class Verdict:
    """Either an answer with its citations, or a refusal with its reason.

    A shown answer has text, at least one citation and `reason=None`. A
    refusal has `answer=None`, no citations and a reason.
    """

    answer: str | None
    citations: tuple[VerifiedCitation, ...]
    reason: RefusalReason | None


def normalise(text: str) -> str:
    """Return `text` with whitespace collapsed and curly quotes straightened.

    Every run of whitespace, line breaks included, becomes one space, and none
    is left at either end. The curly marks ‘ ’ become ' and “ ” become ".

    Nothing else changes: not case, not dashes, not other punctuation. Each
    extra rule here would let through a quote that isn't word for word.
    """
    return " ".join(text.translate(str.maketrans("‘’“”", "''\"\"")).split())


def check_citations(
    citations: Sequence[Citation], retrieved: Sequence[Chunk]
) -> CitationFailure | None:
    """Return None if every citation holds up, or the first failure's reason code.

    `retrieved` is the chunks sent to Claude for this question. Citations are
    checked in order, each against the one chunk it names:

        citation_not_retrieved  its `chunk_id` is not among `retrieved`
        citation_not_found      the chunk was retrieved, but the quote is not
                                in its text, or the quote is blank

    A quote is found when its normalised form is a substring of the chunk's
    normalised text. The title doesn't count: Claude is told not to quote it.

    The quote must be in the chunk it names, not just in any retrieved one.
    Both editions of the fines schedule share most of their lines, so a loose
    match would let last season's rule pass under this season's id, and U18's
    superseded flag, which is read from that id, would never show.

    No citations returns None. Whether an answer needs one is U18's question.
    """
    normalised_texts = {chunk.chunk_id: normalise(chunk.text) for chunk in retrieved}

    for citation in citations:
        if citation.chunk_id not in normalised_texts:
            return "citation_not_retrieved"

        quote = normalise(citation.quote)

        if not quote or quote not in normalised_texts[citation.chunk_id]:
            return "citation_not_found"

    return None


def verify(answer: GroundedAnswer, retrieved: Sequence[Chunk]) -> Verdict:
    """Return the verdict on one reply. The first rule that applies decides it:

        not_in_documents  `answerable` is False. A correct result, not an error.
        empty_answer      `answer` is None or only whitespace
        uncited_answer    there are no citations
        a CitationFailure whatever `check_citations` returns

    If none applies, the answer is shown: its text unchanged, and every
    citation in Claude's order with `superseded` added.

    `superseded` is the opposite of the cited chunk's `is_current`. It comes
    from the chunk, never from the edition in the id or from anything Claude
    wrote (invariant 7). A superseded citation is flagged, not refused: "what
    was the rule last season?" is a fair question.

    A refusal carries nothing Claude wrote. Its text was never checked, so
    "not covered, but most clubs..." must not reach the user.
    """
    error = (
        "not_in_documents"
        if not answer.answerable
        else "empty_answer"
        if not (answer.answer and normalise(answer.answer))
        else "uncited_answer"
        if not answer.citations
        else check_citations(answer.citations, retrieved)
    )

    if error:
        return Verdict(None, (), error)

    superseded = {chunk.chunk_id: not chunk.is_current for chunk in retrieved}
    citations = tuple(
        VerifiedCitation(
            quote=citation.quote,
            chunk_id=citation.chunk_id,
            superseded=superseded[citation.chunk_id],
        )
        for citation in answer.citations
    )

    return Verdict(answer.answer, citations, None)
