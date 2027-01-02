"""Pydantic models shared across the pipeline.

Each model arrives with the unit that first uses it. Names describe the
object, not the product (CLAUDE.md section 6).
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator

from app.config import get_settings


class Chunk(BaseModel):
    """One retrievable piece of the handbook: a section, or part of one.

    Frozen because the verifier and the superseded flag read `text` and
    `is_current` after retrieval; nothing downstream may change them.

    `section_path` is the stable address (`matchday-ops-2026-27#1.1`). Eval
    labels and citations point at it. `chunk_id` equals it unless the section
    was split, in which case each part gets its own suffixed `chunk_id` and
    all parts share the `section_path`.
    """

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    club: str
    edition: str
    is_current: bool
    section_path: str
    title: str
    text: str


def _drop_docstring(schema: dict[str, Any]) -> None:
    schema.pop("description", None)


# For the models Claude fills in. Pydantic copies a class docstring into the
# JSON schema, and the schema is sent to Claude: our notes would become part of
# the prompt, and editing one would change every recorded request.
_REPLY_CONFIG = ConfigDict(extra="forbid", json_schema_extra=_drop_docstring)


class Citation(BaseModel):
    """One quote as Claude wrote it. Unchecked until `verify.py` has seen it.

    There is no `superseded` field: code sets that from the index, and Claude
    is never asked (invariant 7).

    `chunk_id` comes last on purpose. Anthropic's docs warn that a list can
    stop after its first item when each item ends in long free text.
    """

    model_config = _REPLY_CONFIG

    quote: str
    chunk_id: str


class GroundedAnswer(BaseModel):
    """Claude's whole reply. Invariants 3 and 4 live here.

    No field can carry an action, and `extra="forbid"` turns an invented one
    into a ValidationError instead of dropping it silently.

    Claude writes the fields in this order, so the quotes are copied before
    the answer is written. Reordering them changes every recorded request.

    `answer` is None when `answerable` is False. Neither that nor "answerable
    needs a citation" is enforced here: a ValidationError would buy a second
    billed call, and the verifier can settle both for free.
    """

    model_config = _REPLY_CONFIG

    citations: list[Citation]
    answerable: bool
    answer: str | None


class VerifiedCitation(Citation):
    """A citation whose quote `verify.py` found, with its flag from the index.

    `superseded` is True when the cited section belongs to an old edition. It
    says the section was replaced, not that the quoted line changed.
    """

    superseded: bool


class AskRequest(BaseModel):
    """What a visitor sends to `/ask`. Anything invalid is a 422 and costs nothing."""

    model_config = ConfigDict(extra="forbid")

    question: str

    @field_validator("question")
    @classmethod
    def _bounded(cls, question: str) -> str:
        """Trim the question, then require 1 to `max_question_chars` characters.

        Half an emoji, which a browser sends when a length limit cuts one in
        two, becomes "?". It can't be encoded as UTF-8, so the call to Voyage
        would crash on it.
        """
        question = question.strip().encode("utf-8", "replace").decode("utf-8")
        limit = get_settings().max_question_chars
        if not 1 <= len(question) <= limit:
            raise ValueError(f"question must be 1 to {limit} characters")
        return question


class Passage(BaseModel):
    """One retrieved section, shown as it is when Claude couldn't answer.

    `superseded` comes from the index, as on a citation (invariant 7). Without
    it, last season's rule would sit beside this season's with nothing to tell
    them apart.
    """

    chunk_id: str
    title: str
    text: str
    superseded: bool


class AskResponse(BaseModel):
    """What `/ask` sends back: an answer, a refusal, passages, or a cached example.

    An answer has text, at least one citation and `reason=None`. A refusal has
    `answer=None`, no citations and a reason code from `verify.py`.

    `passages` is empty unless Claude failed. Then the reason is
    `passages_only` and it holds the retrieved sections, best first. They are
    search results, not an answer: nothing has checked that they contain one.

    `cached` is True when a spending cap was reached. Everything except
    `request_id` then belongs to a recorded example, `question` included: it is
    the question that was answered, not the one the visitor asked.
    """

    request_id: str
    question: str
    answer: str | None
    citations: list[VerifiedCitation]
    # A default, so the example recorded before this field existed still loads.
    passages: list[Passage] = []
    reason: str | None
    retrieval: Literal["hybrid", "keyword_only"]
    cached: bool
