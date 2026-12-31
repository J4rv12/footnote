"""Pydantic models shared across the pipeline.

Each model arrives with the unit that first uses it. Names describe the
object, not the product (CLAUDE.md section 6).
"""

from typing import Any

from pydantic import BaseModel, ConfigDict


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
