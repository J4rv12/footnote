"""`POST /ask`: one question in, a verified answer or a refusal out.

The fixed steps: validate, rate-limit, embed, retrieve, answer, verify. Each
lives in its own module; this one only connects them and picks the HTTP status.

    200  an answer, or a refusal with its reason. "Not in the documents" is a
         correct result, so it is not an error status. Also the cached
         example, when a spending cap is reached, and the two fallbacks below.
    422  the question is blank, too long, or not JSON. Decided before the rate
         limit, so a typo doesn't use up a visitor's allowance.
    429  this IP has used its hourly allowance
    500  a bug in our code

Degrade, never drop (invariant 5). Voyage fails: keyword search alone, tagged
`retrieval: keyword_only`. Claude fails: the retrieved passages, with the reason
`passages_only`. Both can happen to one question.

`_limiter` is module state, built once per process, and tests replace it.

`app/cached_example.json` is a response this endpoint really gave, saved with
curl and never edited. Ask it again when the test on it fails.
"""

import logging
import time
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request

from app.config import get_settings
from app.embed import embed
from app.index import LoadedIndex
from app.llm import generate_answer
from app.logs import log_event
from app.retrieve import retrieve
from app.schemas import AskRequest, AskResponse, Passage
from app.security import RateLimiter
from app.verify import verify

router = APIRouter(tags=["ask"])

logger = logging.getLogger(__name__)

# Cloudflare sits in front of Render and sets this to the address it saw,
# overwriting anything the client sent. The socket address is Render's proxy,
# shared by every visitor, and X-Forwarded-For starts with whatever the client
# wrote. Ported from SitRep.
CLIENT_IP_HEADER = "True-Client-IP"

_limiter = RateLimiter(limit=get_settings().ask_rate_limit_per_hour, window_seconds=3600)

# Ours for the day, and the Console's for the month. Invariant 6.
SPENDING_CAPS = ("spend_cap_reached", "spend_limit_reached")

# Read at import, so a missing or malformed file fails the deploy.
CACHED_EXAMPLE = AskResponse.model_validate_json(
    (Path(__file__).parent.parent / "cached_example.json").read_text(encoding="utf-8")
)


def client_ip(request: Request) -> str:
    """Return the visitor's IP: `CLIENT_IP_HEADER`, else the socket address.

    The fallback is for local runs, where there is no Cloudflare. If the header
    ever went missing on Render, every visitor would share one allowance: the
    limit would get stricter, never looser.
    """
    header = request.headers.get(CLIENT_IP_HEADER)
    if header:
        return header
    return request.client.host if request.client else "unknown"


async def answer_question(question: str, request_id: str, index: LoadedIndex) -> AskResponse:
    """Run the pipeline on one valid question.

    At either spending cap, returns the cached example under this request's id.
    If Claude failed for any other reason, returns the passages it was sent.

    Voyage and Claude failures don't raise: `embed` and `generate_answer` log
    a reason code and return. Anything raised here is a bug.
    """
    vectors = await embed([question], "query", request_id)
    found = retrieve(question, None if vectors is None else vectors[0], index, get_settings())

    by_id = dict(zip(index.chunk_ids, index.chunks, strict=True))
    chunks = [by_id[chunk_id] for chunk_id in found.chunk_ids]

    generation = await generate_answer(question, chunks, request_id)
    if generation.reason in SPENDING_CAPS:
        return CACHED_EXAMPLE.model_copy(update={"request_id": request_id, "cached": True})
    if generation.answer is None:
        return AskResponse(
            request_id=request_id,
            question=question,
            answer=None,
            citations=[],
            passages=[
                Passage(
                    chunk_id=chunk.chunk_id,
                    title=chunk.title,
                    text=chunk.text,
                    superseded=not chunk.is_current,
                )
                for chunk in chunks
            ],
            reason="passages_only",
            retrieval=found.mode,
            cached=False,
        )

    verdict = verify(generation.answer, chunks)
    return AskResponse(
        request_id=request_id,
        question=question,
        answer=verdict.answer,
        citations=list(verdict.citations),
        reason=verdict.reason,
        retrieval=found.mode,
        cached=False,
    )


def _outcome(response: AskResponse) -> tuple[str, str | None]:
    """Return the log line's outcome and reason code.

    A reason makes the line a WARNING, so `not_in_documents` goes in the
    outcome instead: it is a correct result, and warning about it would bury
    the refusals that mean Claude misquoted something.
    """
    if response.cached:
        return "cached", None  # The "llm" line already warned, with the cap's name.
    if response.reason == "not_in_documents":
        return "not_in_documents", None
    if response.reason == "passages_only":
        return "degraded", "passages_only"  # The "llm" lines say why.
    return ("answered" if response.reason is None else "refused"), response.reason


@router.post("/ask")
async def ask(body: AskRequest, request: Request) -> AskResponse:
    """Answer one question from the handbook. Statuses are in the module docstring.

    Logs one line per request that passes validation, stage "ask", with the
    total time. The question itself is never logged: a visitor may type
    anything into it.

    `async def`, and `allow` has no `await`, so two requests from one IP can't
    both take the last free slot.
    """
    request_id = uuid4().hex
    started = time.perf_counter()

    def log(outcome: str, reason: str | None, *, exc_info: bool = False) -> None:
        latency_ms = (time.perf_counter() - started) * 1000
        log_event(
            logger,
            request_id=request_id,
            stage="ask",
            outcome=outcome,
            latency_ms=latency_ms,
            reason=reason,
            exc_info=exc_info,
        )

    if not _limiter.allow(client_ip(request)):
        log("refused", "rate_limited")
        raise HTTPException(status_code=429, detail="Question limit reached for this hour")

    try:
        response = await answer_question(body.question, request_id, request.app.state.index)
    # The one broad except in app/ (CLAUDE.md section 6). Without it a bug
    # still returns a 500, but its traceback has no request_id to search for.
    except Exception:
        log("failed", "internal_error", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal error") from None

    log(*_outcome(response))
    return response
