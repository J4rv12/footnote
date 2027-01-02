"""A question and its retrieved chunks in, a `GroundedAnswer` out. Invariants 3 to 6.

`request_answer` makes exactly one Claude call. It returns a reply that parsed,
or raises `AnswerFailed` with a reason code and whether asking again could
help. `generate_answer` is what `/ask` calls: it checks the daily cap before
each attempt, retries at most once, and logs one line per attempt.

Nothing here checks a quote. A reply that parsed can still cite something the
handbook never said; `verify.py` decides that.

Two differences from SitRep, which this is ported from:

    messages.create, not messages.parse   `parse` raises on a refusal or a
        cut-off reply before the stop reason and usage can be read, so a
        refusal would look like broken JSON and buy a second billed call.
    no SDK retries                        The SDK's default of two, inside our
        two attempts, could send six requests for one question. Invariant 6
        allows two, and the ledger must see each one.

This module never imports `retrieve.py` (CLAUDE.md section 6).
"""

import html
import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import anthropic
from anthropic.types import Message, Usage
from pydantic import ValidationError

from app.config import get_settings
from app.logs import log_event
from app.schemas import Chunk, GroundedAnswer

PROMPT_VERSION = "answer_v1"

# Read at import, so a missing or renamed prompt fails the deploy rather than
# the first real question.
SYSTEM_PROMPT = (Path(__file__).parent / "prompts" / f"{PROMPT_VERSION}.md").read_text(
    encoding="utf-8"
)

ANSWER_FORMAT = {"type": "json_schema", "schema": anthropic.transform_schema(GroundedAnswer)}

# A Console spend limit answers 400 with a message that starts like this, for
# the organization and for a workspace. There is no error code to match on.
_SPEND_LIMIT_PREFIX = "You have reached your specified"

logger = logging.getLogger(__name__)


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


# --- one attempt --------------------------------------------------------------


class AnswerFailed(Exception):
    """One attempt that produced no usable answer.

    `retry` is True when a second attempt could go differently. `cost_usd` is
    what the attempt cost, or 0.0 when the API sent back no usage.
    """

    def __init__(self, reason: str, *, retry: bool, cost_usd: float = 0.0) -> None:
        super().__init__(reason)
        self.reason = reason
        self.retry = retry
        self.cost_usd = cost_usd


@lru_cache
def get_client() -> anthropic.AsyncAnthropic:
    """Return the process-wide client, built once so its connections are reused."""
    settings = get_settings()
    return anthropic.AsyncAnthropic(
        api_key=settings.anthropic_api_key,
        timeout=settings.anthropic_timeout_seconds,
        max_retries=0,
    )


def cost_usd(usage: Usage) -> float:
    """Price one reply from its `usage`, at the configured list prices.

    The tier depends on the whole prompt. `input_tokens` leaves out cached
    tokens, so reads and writes are added back before choosing it.
    """
    settings = get_settings()
    read = usage.cache_read_input_tokens or 0
    written = usage.cache_creation_input_tokens or 0
    is_long = usage.input_tokens + read + written > settings.anthropic_long_prompt_tokens
    prices = settings.anthropic_long_prices if is_long else settings.anthropic_prices
    return (
        usage.input_tokens * prices.input
        + usage.output_tokens * prices.output
        + read * prices.cache_read
        + written * prices.cache_write
    ) / 1_000_000


def worst_case_cost_usd() -> float:
    """The most one `/ask` attempt can cost: the input bound plus `max_tokens`."""
    settings = get_settings()
    return cost_usd(
        Usage(
            input_tokens=settings.anthropic_max_input_tokens,
            output_tokens=settings.anthropic_max_tokens,
        )
    )


def _is_spend_limit(error: anthropic.BadRequestError) -> bool:
    body = error.body
    if not isinstance(body, dict) or not isinstance(body.get("error"), dict):
        return False
    return str(body["error"].get("message", "")).startswith(_SPEND_LIMIT_PREFIX)


async def request_answer(
    question: str, chunks: Sequence[Chunk], client: anthropic.AsyncAnthropic
) -> tuple[GroundedAnswer, float]:
    """Make one Claude call; return the parsed reply and its cost in USD.

    Raises `AnswerFailed` with one of these reason codes:

        reason               retry   meaning
        llm_invalid_output   yes     a finished reply that breaks `GroundedAnswer`
        llm_stop_max_tokens  yes     cut off by `anthropic_max_tokens`
        llm_stop_<reason>    no      any other early stop, such as `refusal`
        llm_timeout          yes     no reply within `anthropic_timeout_seconds`
        llm_unreachable      yes     DNS, TLS or connection failure
        llm_malformed        yes     a 200 that isn't an API reply, such as a
                                     proxy's HTML page
        spend_limit_reached  no      the monthly limit set in the Console
        llm_status_<code>    429 and 5xx only
    """
    settings = get_settings()
    try:
        response = await client.messages.create(
            model=settings.anthropic_model,
            max_tokens=settings.anthropic_max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": build_user_message(question, chunks)}],
            output_config={"effort": settings.anthropic_effort, "format": ANSWER_FORMAT},
        )
    # APITimeoutError subclasses APIConnectionError, so it must be caught first.
    except anthropic.APITimeoutError as e:
        raise AnswerFailed("llm_timeout", retry=True) from e
    except anthropic.APIConnectionError as e:
        raise AnswerFailed("llm_unreachable", retry=True) from e
    except anthropic.APIStatusError as e:
        if isinstance(e, anthropic.BadRequestError) and _is_spend_limit(e):
            raise AnswerFailed("spend_limit_reached", retry=False) from e
        retry = e.status_code == 429 or e.status_code >= 500
        raise AnswerFailed(f"llm_status_{e.status_code}", retry=retry) from e
    except json.JSONDecodeError as e:
        raise AnswerFailed("llm_malformed", retry=True) from e

    # The SDK hands back a plain str when a 200 isn't JSON.
    if not isinstance(response, Message):
        raise AnswerFailed("llm_malformed", retry=True)

    cost = cost_usd(response.usage)
    if response.stop_reason != "end_turn":
        raise AnswerFailed(
            f"llm_stop_{response.stop_reason}",
            retry=response.stop_reason == "max_tokens",
            cost_usd=cost,
        )

    # Thinking blocks come first, so pick text blocks by type, not position.
    text = "".join(block.text for block in response.content if block.type == "text")
    try:
        return GroundedAnswer.model_validate_json(text), cost
    except ValidationError as e:
        raise AnswerFailed("llm_invalid_output", retry=True, cost_usd=cost) from e


# --- the daily cap --------------------------------------------------------------


class SpendLedger:
    """Today's charges against the daily cap, in this process. Invariant 6.

    The caller charges the worst case before every attempt and nothing is
    refunded. Real calls cost less, so the cap trips early. In exchange, the
    check and the charge happen in one step with no `await` between them, so
    no number of questions in flight can take the total past the cap.

    A restart starts the day at zero. The limit that survives one is the
    monthly limit on Footnote's Console workspace.
    """

    def __init__(self, cap_usd: float, clock: Callable[[], datetime] | None = None) -> None:
        """Build a ledger with nothing charged. A cap of 0 refuses every charge.

        `clock` returns a timezone-aware datetime, by default the time now.
        """
        self._cap_usd = cap_usd
        self._clock = clock if clock is not None else lambda: datetime.now(UTC)
        self._totals: dict[str, float] = {}

    def try_spend(self, amount_usd: float) -> bool:
        """Charge `amount_usd` and return True if today's total stays within the cap.

        Otherwise charge nothing and return False. A total exactly at the cap
        is within it. The day is the UTC date, whatever the clock's timezone.
        """
        day = self._clock().astimezone(UTC).date().isoformat()
        total = self._totals.get(day, 0.0) + amount_usd
        if total > self._cap_usd:
            return False
        self._totals[day] = total
        return True


_ledger = SpendLedger(get_settings().daily_spend_cap_usd)


# --- what /ask calls ------------------------------------------------------------


@dataclass(frozen=True)
class Generation:
    """What came of one question: an answer or a reason code, never both.

    `answer` parsed, but its quotes are unchecked. `reason` is the last
    attempt's. `/ask` needs it to choose between a cached example (either cap:
    `spend_cap_reached` or `spend_limit_reached`) and the bare passages
    (anything else). `cost_usd` adds up every attempt that reported its usage; a
    timed-out one may have been billed without telling us.
    """

    answer: GroundedAnswer | None
    reason: str | None
    cost_usd: float


async def generate_answer(
    question: str,
    chunks: Sequence[Chunk],
    request_id: str,
    *,
    client: anthropic.AsyncAnthropic | None = None,
    ledger: SpendLedger | None = None,
) -> Generation:
    """Ask Claude, at most `llm_max_attempts` times. Never raises `AnswerFailed`.

    Each attempt first charges the worst case to the ledger. If the cap
    refuses it, no call is made and the reason is `spend_cap_reached`. That is
    our daily cap; `spend_limit_reached` is the Console's monthly one.

    No pause before the retry: a person is waiting, and the fallback, the
    passages themselves, is useful now.

    Logs one line per attempt, stage "llm", outcome "ok" or "degraded".
    `client` and `ledger` exist for tests and the eval.
    """
    client = client if client is not None else get_client()
    ledger = ledger if ledger is not None else _ledger
    answer: GroundedAnswer | None = None
    reason: str | None = None
    total = 0.0

    for _ in range(get_settings().llm_max_attempts):
        started = time.perf_counter()
        retry = False
        if not ledger.try_spend(worst_case_cost_usd()):
            reason = "spend_cap_reached"
        else:
            try:
                answer, cost = await request_answer(question, chunks, client)
                reason = None
            except AnswerFailed as e:
                reason, retry, cost = e.reason, e.retry, e.cost_usd
            total += cost
        log_event(
            logger,
            request_id=request_id,
            stage="llm",
            outcome="ok" if reason is None else "degraded",
            latency_ms=(time.perf_counter() - started) * 1000,
            reason=reason,
        )
        if not retry:
            break

    return Generation(answer=answer, reason=reason, cost_usd=total)
