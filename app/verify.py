"""Check Claude's citations against the chunks it was sent. Invariant 1.

Code, not a model: "are these words in that section?" has one right answer, and
it comes out the same every time. An LLM judge would give an opinion.

What this can't catch: a real quote under an answer that says something else.
The verifier proves the line exists, not that the answer follows from it. The
eval's human marks measure that.

Pure: no I/O, no config, no logging. `/ask` logs the outcome.
"""

from collections.abc import Sequence
from typing import Literal

from app.schemas import Chunk, Citation

CitationFailure = Literal["citation_not_found", "citation_not_retrieved"]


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
