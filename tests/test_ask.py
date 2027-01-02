"""`/ask` from the outside: what it accepts, what it sends back, what it logs.

Every test goes through the real endpoint, index, retriever and verifier. Only
the two network calls are replaced, at the transport.

Both replies are real. Voyage's is the recorded vector for eval question e07.
Claude's was recorded in U16 for the same question in other words; its
citation, last season's reporting time, is in the top 5 for e07 too. Replies
changed for a test say so where they appear.
"""

import json
import logging
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import anthropic
import httpx
import httpx2
import pytest
from fastapi.testclient import TestClient

from app import llm
from app.config import get_settings
from app.embed import embed
from app.main import app
from app.routes import ask as route
from app.schemas import Citation, GroundedAnswer
from app.security import RateLimiter
from app.verify import verify

ROOT = Path(__file__).resolve().parent.parent


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


QUESTION = next(r for r in _lines(ROOT / "eval" / "dataset.jsonl") if r["id"] == "e07")["question"]
VOYAGE_BODY = next(r for r in _lines(ROOT / "eval" / "recordings.jsonl") if r["case"] == "e07")[
    "response"
]
CLAUDE_BODY = json.loads(
    (ROOT / "tests" / "fixtures" / "anthropic_answer_last_season.json").read_bytes()
)["response"]
REPLY = json.loads(CLAUDE_BODY["content"][0]["text"])

client = TestClient(app)


@dataclass
class Network:
    """What the two fake services reply with, and how often each was called."""

    claude_status: int = 200
    claude_reply: dict = field(default_factory=lambda: REPLY)
    claude_error: str | None = None
    voyage_is_down: bool = False
    voyage_calls: int = 0
    claude_calls: int = 0

    def voyage(self, request: httpx.Request) -> httpx.Response:
        self.voyage_calls += 1
        if self.voyage_is_down:
            raise httpx.ReadTimeout("simulated", request=request)
        return httpx.Response(200, json=VOYAGE_BODY)

    def claude(self, request: httpx2.Request) -> httpx2.Response:
        self.claude_calls += 1
        if self.claude_error is not None:
            error = {"type": "invalid_request_error", "message": self.claude_error}
            return httpx2.Response(self.claude_status, json={"type": "error", "error": error})
        content = [{"type": "text", "text": json.dumps(self.claude_reply)}]
        return httpx2.Response(self.claude_status, json={**CLAUDE_BODY, "content": content})


@pytest.fixture(autouse=True)
def network(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> Network:
    """Replace both services, and give each test an unused limiter and ledger."""
    caplog.set_level(logging.INFO, logger="app")
    fake = Network()
    monkeypatch.setattr(route, "embed", partial(embed, transport=httpx.MockTransport(fake.voyage)))
    claude = llm.get_client().with_options(
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(fake.claude))
    )
    monkeypatch.setattr(llm, "get_client", lambda: claude)
    monkeypatch.setattr(llm, "_ledger", llm.SpendLedger(1.0))
    limit = get_settings().ask_rate_limit_per_hour
    monkeypatch.setattr(route, "_limiter", RateLimiter(limit=limit, window_seconds=3600))
    return fake


def post(question: str = QUESTION, **headers: str) -> httpx.Response:
    names = {name.replace("_", "-"): value for name, value in headers.items()}
    return client.post("/ask", json={"question": question}, headers=names)


def ask_line(caplog: pytest.LogCaptureFixture) -> logging.LogRecord:
    """The one line this request logged for stage "ask"."""
    (line,) = [r for r in caplog.records if getattr(r, "stage", None) == "ask"]
    return line


# --- answers and refusals -------------------------------------------------------


def test_a_question_comes_back_answered_with_its_source_flagged() -> None:
    """The whole pipeline: last season's rule, quoted, and marked as last season's."""
    response = post()

    assert response.status_code == 200
    body = response.json()
    assert body.pop("request_id")
    assert body == {
        "question": QUESTION,
        "answer": REPLY["answer"],
        "citations": [{**REPLY["citations"][0], "superseded": True}],
        "passages": [],
        "reason": None,
        "retrieval": "hybrid",
        "cached": False,
    }


def test_a_fabricated_quote_never_reaches_the_visitor(
    network: Network, caplog: pytest.LogCaptureFixture
) -> None:
    """Invariant 1. The recorded reply, with one number in its quote changed."""
    (citation,) = REPLY["citations"]
    fake = {**citation, "quote": citation["quote"].replace("3 h 15 min", "9 h 15 min")}
    network.claude_reply = {**REPLY, "citations": [fake]}

    response = post()

    assert response.status_code == 200
    body = response.json()
    assert (body["answer"], body["citations"]) == (None, [])
    assert body["reason"] == "citation_not_found"
    assert "9 h 15 min" not in response.text
    assert ask_line(caplog).levelno == logging.WARNING


def test_a_real_quote_claude_was_never_sent_is_refused(network: Network) -> None:
    """Invariant 1: word for word from the handbook, but not retrieved for this question."""
    unsent = {"quote": "Feet stay off the seats.", "chunk_id": "away-travel-2026-27#1.2"}
    network.claude_reply = {**REPLY, "citations": [unsent]}

    assert post().json()["reason"] == "citation_not_retrieved"


def test_not_in_the_documents_is_a_normal_result(
    network: Network, caplog: pytest.LogCaptureFixture
) -> None:
    """Invariant 2: a 200, and no warning in the log."""
    network.claude_reply = {"citations": [], "answerable": False, "answer": None}

    response = post()

    assert response.status_code == 200
    assert response.json()["reason"] == "not_in_documents"
    line = ask_line(caplog)
    assert (line.levelno, line.outcome) == (logging.INFO, "not_in_documents")


# --- what it accepts ------------------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(b'{"question": ""}', id="empty"),
        pytest.param(b'{"question": " \\n\\t "}', id="blank"),
        pytest.param(json.dumps({"question": "x" * 501}).encode(), id="too-long"),
        pytest.param(b'{"question": "What is VIPER?", "top_k": 50}', id="unknown-field"),
        pytest.param(b"What is VIPER?", id="not-json"),
    ],
)
def test_a_bad_request_is_422_and_costs_nothing(
    network: Network, monkeypatch: pytest.MonkeyPatch, body: bytes
) -> None:
    """Not a paid call, and not one of the visitor's questions either."""
    monkeypatch.setattr(route, "_limiter", RateLimiter(limit=1, window_seconds=3600))

    response = client.post("/ask", content=body, headers={"Content-Type": "application/json"})

    assert response.status_code == 422
    assert (network.voyage_calls, network.claude_calls) == (0, 0)
    assert post().status_code == 200, "the bad request used up the allowance"


def test_a_question_is_trimmed_before_it_is_measured() -> None:
    assert post("  " + "x" * 500 + "\n").json()["question"] == "x" * 500


def test_half_an_emoji_does_not_crash_the_question() -> None:
    """JavaScript cuts strings by UTF-16 unit, so a length limit can split one."""
    response = client.post(
        "/ask",
        content=b'{"question": "What is VIPER? \\ud83d"}',
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 200
    assert response.json()["question"] == "What is VIPER? ?"


# --- the rate limit -------------------------------------------------------------


def test_over_the_limit_is_429_and_calls_nothing(network: Network) -> None:
    """Ten an hour, the production setting."""
    statuses = [post().status_code for _ in range(11)]

    assert statuses == [200] * 10 + [429]
    assert (network.voyage_calls, network.claude_calls) == (10, 10)


def test_visitors_are_told_apart_by_the_header_cloudflare_sets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(route, "_limiter", RateLimiter(limit=1, window_seconds=3600))
    assert post(True_Client_IP="1.1.1.1").status_code == 200
    assert post(True_Client_IP="1.1.1.1").status_code == 429

    assert post(True_Client_IP="2.2.2.2").status_code == 200


def test_x_forwarded_for_cannot_buy_more_questions(monkeypatch: pytest.MonkeyPatch) -> None:
    """A script can put a new address in it on every request."""
    monkeypatch.setattr(route, "_limiter", RateLimiter(limit=1, window_seconds=3600))
    assert post(True_Client_IP="1.1.1.1", X_Forwarded_For="5.5.5.5").status_code == 200

    assert post(True_Client_IP="1.1.1.1", X_Forwarded_For="6.6.6.6").status_code == 429


# --- the spending caps ----------------------------------------------------------


def assert_is_the_cached_example(response: httpx.Response) -> None:
    """Labelled as cached, and carrying the example's question, not the visitor's."""
    assert response.status_code == 200
    body = response.json()
    example = route.CACHED_EXAMPLE
    assert body["cached"] is True
    assert body["question"] == example.question != QUESTION
    assert body["answer"] == example.answer
    assert body["request_id"] != example.request_id


def test_the_daily_cap_serves_the_cached_example(
    network: Network, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(llm, "_ledger", llm.SpendLedger(0.0))

    assert_is_the_cached_example(post())
    assert network.claude_calls == 0
    assert ask_line(caplog).outcome == "cached"


def test_the_monthly_limit_serves_the_cached_example(network: Network) -> None:
    """The Console's limit: Anthropic refuses the call, and we don't retry."""
    network.claude_status = 400
    network.claude_error = "You have reached your specified workspace API usage limits."

    assert_is_the_cached_example(post())
    assert network.claude_calls == 1


def test_the_cached_example_still_matches_the_handbook() -> None:
    """A corpus edit could leave an old rule in it, shown to visitors as current.

    Runs the real verifier on it against today's index. It can't tell whether
    the answer says more than its quotes do: a person checks that.
    """
    example = route.CACHED_EXAMPLE
    index = app.state.index
    cited = {citation.chunk_id for citation in example.citations}
    answer = GroundedAnswer(
        citations=[Citation(quote=c.quote, chunk_id=c.chunk_id) for c in example.citations],
        answerable=True,
        answer=example.answer,
    )

    verdict = verify(answer, [chunk for chunk in index.chunks if chunk.chunk_id in cited])

    assert verdict.reason is None
    assert list(verdict.citations) == example.citations
    assert not any(citation.superseded for citation in example.citations)
    assert (example.retrieval, example.cached) == ("hybrid", False)


# --- the two fallbacks ----------------------------------------------------------


def warnings_for(caplog: pytest.LogCaptureFixture) -> list[tuple[str, str]]:
    """The stage and reason code of every line logged as a warning, in order."""
    return [(r.stage, r.reason) for r in caplog.records if r.levelno == logging.WARNING]


def test_voyage_down_still_answers_by_keyword_search(
    network: Network, caplog: pytest.LogCaptureFixture
) -> None:
    network.voyage_is_down = True

    body = post().json()

    assert body["retrieval"] == "keyword_only"
    assert body["answer"] == REPLY["answer"]
    assert network.voyage_calls == 1, "invariant 6 allows one embedding call"
    assert warnings_for(caplog) == [("embed", "voyage_timeout")]


@pytest.mark.parametrize(
    ("status", "reply", "reason"),
    [
        pytest.param(500, REPLY, "llm_status_500", id="outage"),
        pytest.param(200, {"answer": "Ask the kit man."}, "llm_invalid_output", id="invalid"),
    ],
)
def test_claude_failing_twice_returns_the_passages(
    network: Network, caplog: pytest.LogCaptureFixture, status: int, reply: dict, reason: str
) -> None:
    """Exactly what Claude was sent, in order, with last season's rule marked."""
    network.claude_status, network.claude_reply = status, reply

    response = post()

    assert response.status_code == 200
    body = response.json()
    assert (body["answer"], body["citations"]) == (None, [])
    assert (body["reason"], body["retrieval"]) == ("passages_only", "hybrid")
    assert "kit man" not in response.text

    index = app.state.index
    by_id = dict(zip(index.chunk_ids, index.chunks, strict=True))
    assert len(body["passages"]) == 5
    assert all(p["text"] == by_id[p["chunk_id"]].text for p in body["passages"])
    assert [(p["chunk_id"], p["superseded"]) for p in body["passages"][:2]] == [
        ("matchday-ops-2025-26#1.1", True),
        ("matchday-ops-2026-27#1.1", False),
    ]

    assert network.claude_calls == 2
    assert warnings_for(caplog) == [("llm", reason), ("llm", reason), ("ask", "passages_only")]


def test_both_down_still_returns_passages(network: Network) -> None:
    network.voyage_is_down = True
    network.claude_status = 500

    body = post().json()

    assert (body["reason"], body["retrieval"]) == ("passages_only", "keyword_only")
    assert "matchday-ops-2025-26#1.1" in [p["chunk_id"] for p in body["passages"]]


# --- bugs and the log ---------------------------------------------------------


def test_a_bug_is_a_500_with_its_traceback_in_the_log(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(*args: object) -> None:
        raise RuntimeError("the bug")

    monkeypatch.setattr(route, "verify", broken)

    response = post()

    assert response.status_code == 500
    assert "the bug" not in response.text
    line = ask_line(caplog)
    assert (line.levelno, line.reason) == (logging.ERROR, "internal_error")
    assert "the bug" in str(line.exc_info[1])


def test_one_request_id_joins_the_response_to_every_log_line(
    caplog: pytest.LogCaptureFixture,
) -> None:
    request_id = post().json()["request_id"]

    assert [(r.stage, r.request_id) for r in caplog.records if hasattr(r, "stage")] == [
        ("embed", request_id),
        ("llm", request_id),
        ("ask", request_id),
    ]


def test_the_question_is_never_logged(caplog: pytest.LogCaptureFixture) -> None:
    post("My salary is 90000, is that fair?")

    assert "90000" not in caplog.text
