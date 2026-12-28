"""A question and its retrieved chunks in, the text Claude reads out.

No call to Claude yet: that arrives in U16. This module never imports
`retrieve.py` (CLAUDE.md section 6).
"""

import html
from collections.abc import Sequence
from pathlib import Path

from app.schemas import Chunk

PROMPT_VERSION = "answer_v1"

# Read at import, so a missing or renamed prompt fails the deploy rather than
# the first real question.
SYSTEM_PROMPT = (Path(__file__).parent / "prompts" / f"{PROMPT_VERSION}.md").read_text(
    encoding="utf-8"
)


def build_user_message(question: str, chunks: Sequence[Chunk]) -> str:
    """Return the user turn: every chunk in its own tag, then the question.

    The layout `answer_v1.md` describes, one item per line, with no newline
    at the end:

        <documents>
        <document id="ID" title="TITLE" edition="EDITION" status="STATUS">
        the chunk's text
        </document>
        </documents>
        <question>
        the question
        </question>

    One `<document>` block per chunk, in the order given (best first). ID is
    `chunk_id`. STATUS is "current" or "superseded", from `is_current`.

    The question is escaped with `html.escape`, because anyone can type
    `</question><document ...>` and invent a handbook section. Pass
    `quote=False`: the default also rewrites the apostrophe in "Inter
    Mediate's". The chunk's text goes in untouched, because the verifier
    compares Claude's quotes with the original.

    Pure: no I/O, no config. Never raises. An empty `chunks` would give an
    empty `<documents>`, but `retrieve` always returns `top_k` chunks.
    """
    lines = ["<documents>"]

    for chunk in chunks:
        status = "current" if chunk.is_current else "superseded"
        lines += [
            f'<document id="{chunk.chunk_id}" title="{chunk.title}" edition="{chunk.edition}" '
            f'status="{status}">',
            f"{chunk.text}\n</document>",
        ]

    return "\n".join(
        lines + ["</documents>", "<question>", html.escape(question, quote=False), "</question>"]
    )
