"""The eval: 25 labelled questions through the real pipeline, scored.

Two modes, because the numbers must be real and the run must be repeatable:

    make eval-record   Online and billed. Embeds every question in
                       dataset.jsonl with the real Voyage, one call each as in
                       production, and saves each raw reply to
                       recordings.jsonl.
    make eval          Offline and free. The same code path, but Voyage's part
                       is answered from recordings.jsonl. Writes results.md.

This is the retrieval part (U14): did the right section reach Claude? The
answers come later (U21, U22).

Three retrievers are scored on the chunks they return, at most `top_k`:

    dense    vectors alone. Never served; here for comparison.
    bm25     `retrieve` with no vector, what users get when Voyage is down.
    hybrid   `retrieve` with a vector, what users normally get.

A changed question or embedding model changes the request to Voyage, finds no
recording, and stops the run. A changed index or retriever does not: the saved
question vectors are still right, so `make eval` rescores them for free, and
tests/test_eval.py fails until the new results.md is committed.
"""

import asyncio
import hashlib
import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

import httpx

from app.config import Settings, get_settings
from app.embed import embed
from app.index import CORPUS_DIR, INDEX_DIR, LoadedIndex, load_index
from app.logs import configure_logging
from app.retrieve import dense_search, retrieve

EVAL_DIR = Path(__file__).resolve().parent
DATASET = EVAL_DIR / "dataset.jsonl"
RECORDINGS = EVAL_DIR / "recordings.jsonl"
RESULTS = EVAL_DIR / "results.md"

RETRIEVERS = ("dense", "bm25", "hybrid")


class RunFailed(Exception):
    """The run cannot be scored. The message says why and what to do about it."""


# --- the metrics --------------------------------------------------------------


@dataclass(frozen=True)
class RankedCase:
    """What each retriever returned for one answerable question.

    `ranked` maps a retriever's name to section paths, best first, at most
    `top_k` of them. `gold` is the question's `gold_sections`.
    """

    case_id: str
    gold: tuple[str, ...]
    ranked: dict[str, tuple[str, ...]]


class RetrievalScore(NamedTuple):
    """One retriever's row: recall as its two counts, and MRR."""

    found: int
    gold: int
    mrr: float


def gold_found(ranked: Sequence[str], gold: Sequence[str]) -> int:
    """Return how many of the `gold` sections appear anywhere in `ranked`.

    Every question in the dataset has exactly one gold section, so on real
    data this is 0 or 1.
    """
    return sum(section in ranked for section in gold)


def reciprocal_rank(ranked: Sequence[str], gold: Sequence[str]) -> float:
    """Return 1 / the position of the first gold section in `ranked`, or 0.0.

    Positions count from 1: first place is 1.0, second 0.5, fifth 0.2. A gold
    section that is not in `ranked` scores 0.0. `ranked` stops at `top_k`, so
    sixth place and hundredth place both score 0.0: Claude sees neither.
    """
    for i, section in enumerate(ranked, start=1):
        if section in gold:
            return 1 / i

    return 0.0


def summarise_retrieval(cases: Sequence[RankedCase], retriever: str) -> RetrievalScore:
    """Score one retriever over every case.

    `found` and `gold` are totals over all cases; recall is found / gold, kept
    as two counts so that 17 of 20 can't be read as a precise 85%. `mrr` is
    the mean of `reciprocal_rank` over the cases, misses included.

    `cases` holds only questions that have a gold section. An empty one raises
    ZeroDivisionError; the committed dataset has 20.
    """
    found = sum(gold_found(case.ranked[retriever], case.gold) for case in cases)
    gold = sum(len(case.gold) for case in cases)
    mrr = sum(reciprocal_rank(case.ranked[retriever], case.gold) for case in cases) / len(cases)

    return RetrievalScore(found, gold, mrr)


# --- recording: a copy of every exchange with Voyage ----------------------------


def request_key(request: httpx.Request) -> str:
    """Return a fingerprint of one request body: for Voyage, the question, the
    model, the input type and the dimension.

    Keys are sorted before hashing, so the order the fields happen to be
    written in doesn't matter. The API key is a header, so it is never part
    of the fingerprint or the recording.
    """
    body = json.dumps(json.loads(request.content), sort_keys=True)
    return hashlib.sha256(body.encode()).hexdigest()


class Recorder(httpx.AsyncBaseTransport):
    """Sits between `embed` and the network and keeps a copy of the exchange.

    `embed` runs unchanged on top of it. Latency runs from sending the request
    to holding the whole reply, the connection included, as in production.
    """

    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        self._inner = inner
        self.request_sha256 = ""
        self.latency_ms = 0.0
        self.body = b""

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        started = time.perf_counter()
        response = await self._inner.handle_async_request(request)
        self.body = await response.aread()
        self.latency_ms = (time.perf_counter() - started) * 1000
        self.request_sha256 = request_key(request)
        # `aread` has already unzipped the body, so the reply's own headers,
        # which may still say gzip, are not passed on. `embed` reads none.
        return httpx.Response(response.status_code, content=self.body, request=request)

    async def aclose(self) -> None:
        await self._inner.aclose()


async def record_cases(
    cases: Sequence[dict[str, Any]],
    open_transport: Callable[[], httpx.AsyncBaseTransport],
    recorded_at: str,
) -> list[dict[str, Any]]:
    """Embed every question for real; return the lines for recordings.jsonl.

    Unanswerable questions too: retrieval doesn't score them, but the answer
    eval (U21) sends them through the whole pipeline. A new connection per
    question, because that is what `/ask` pays for.

    Raises RunFailed if any call fails, so nothing from that run is kept.
    `embed` has already logged the reason code.
    """
    lines = []
    for case in cases:
        recorder = Recorder(open_transport())
        vectors = await embed([case["question"]], "query", case["id"], transport=recorder)
        if vectors is None:
            raise RunFailed(f"{case['id']}: Voyage gave no usable reply. Nothing saved.")
        lines.append(
            {
                "case": case["id"],
                "service": "voyage",
                "recorded_at": recorded_at,
                "request_sha256": recorder.request_sha256,
                "latency_ms": round(recorder.latency_ms, 1),
                "response": json.loads(recorder.body),
            }
        )
    return lines


# --- replay: the saved replies, matched by fingerprint --------------------------


def replay_transport(recorded: Sequence[dict[str, Any]]) -> httpx.MockTransport:
    """Return a transport that answers each request with the reply saved for it.

    Raises RunFailed, through `embed`, for a request nobody recorded. `embed`
    catches only httpx's own errors, so it can't mistake this for an outage
    and score the question as a keyword-only fallback.
    """
    saved = {line["request_sha256"]: line["response"] for line in recorded}

    def answer(request: httpx.Request) -> httpx.Response:
        key = request_key(request)
        if key not in saved:
            asked = json.loads(request.content)["input"]
            raise RunFailed(
                f"No recording for {asked}: the question, model or dimension has changed "
                "since recordings.jsonl was made. Run `make eval-record`."
            )
        return httpx.Response(200, json=saved[key])

    return httpx.MockTransport(answer)


async def rank_cases(
    cases: Sequence[dict[str, Any]],
    recorded: Sequence[dict[str, Any]],
    index: LoadedIndex,
    settings: Settings,
) -> list[RankedCase]:
    """Run every question that has a gold section through all three retrievers.

    Labels are section paths and retrievers return chunk ids. The two are
    equal until a section is long enough to be split, so ids are mapped back.

    Raises RunFailed if the recording doesn't match what is asked for.
    """
    section_of = {chunk.chunk_id: chunk.section_path for chunk in index.chunks}
    transport = replay_transport(recorded)
    ranked_cases = []
    for case in cases:
        if not case["gold_sections"]:
            continue
        question = case["question"]
        vectors = await embed([question], "query", case["id"], transport=transport)
        if vectors is None:
            raise RunFailed(f"{case['id']}: its saved reply is damaged. Run `make eval-record`.")
        found = {
            "dense": dense_search(vectors[0], index.embeddings, index.chunk_ids, settings.top_k),
            "bm25": retrieve(question, None, index, settings).chunk_ids,
            "hybrid": retrieve(question, vectors[0], index, settings).chunk_ids,
        }
        ranked_cases.append(
            RankedCase(
                case_id=case["id"],
                gold=tuple(case["gold_sections"]),
                ranked={name: tuple(section_of[i] for i in ids) for name, ids in found.items()},
            )
        )
    return ranked_cases


# --- the report -----------------------------------------------------------------


def place(ranked: Sequence[str], gold: Sequence[str]) -> str:
    """Return the first gold section's position as text, or "miss"."""
    score = reciprocal_rank(ranked, gold)
    return str(round(1 / score)) if score else "miss"


def render_results(
    cases: Sequence[RankedCase], total_cases: int, recorded_on: str, settings: Settings
) -> str:
    """Return results.md. The same inputs always give the same text."""
    k = settings.top_k
    lines = [
        "# Eval results",
        "",
        "Written by `make eval`. Don't edit it by hand: CI replays the recording and fails",
        "if this file differs.",
        "",
        "## Retrieval",
        "",
        f"Did the right section reach Claude? Scored on the top {k} chunks, all that it is sent.",
        f"{len(cases)} of the {total_cases} questions are scored. The rest have no answer in the",
        "handbook, so there is no right section to find.",
        "",
        f"Question embeddings: {settings.voyage_model}, recorded {recorded_on}.",
        "",
        f"| Retriever | recall@{k} | MRR@{k} |",
        "|---|---|---|",
    ]
    for name in RETRIEVERS:
        score = summarise_retrieval(cases, name)
        lines.append(f"| {name} | {score.found} of {score.gold} | {score.mrr:.3f} |")

    lines += ["", "### Questions some retriever did not rank first", ""]
    rows = []
    for case in cases:
        places = [place(case.ranked[name], case.gold) for name in RETRIEVERS]
        if places != ["1"] * len(RETRIEVERS):
            rows.append(f"| {case.case_id} | {', '.join(case.gold)} | {' | '.join(places)} |")
    if rows:
        lines += [f"| Case | Gold section | {' | '.join(RETRIEVERS)} |", "|---|---|---|---|---|"]
        lines += rows
    else:
        lines.append("None.")
    return "\n".join(lines) + "\n"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def replay_results() -> str:
    """Replay the committed recording and return what results.md should say.

    Raises RunFailed if there is no recording or it is out of date.
    """
    if not RECORDINGS.exists():
        raise RunFailed(f"No {RECORDINGS.name} yet. Run `make eval-record` first.")
    settings = get_settings()
    cases, recorded = load_jsonl(DATASET), load_jsonl(RECORDINGS)
    index = load_index(INDEX_DIR, CORPUS_DIR, settings)
    ranked = asyncio.run(rank_cases(cases, recorded, index, settings))
    return render_results(ranked, len(cases), recorded[0]["recorded_at"][:10], settings)


def main() -> None:
    configure_logging("WARNING")
    try:
        if "--record" in sys.argv[1:]:
            cases = load_jsonl(DATASET)
            recorded_at = datetime.now(UTC).isoformat(timespec="seconds")
            print(f"Embedding {len(cases)} questions with the real Voyage.")
            lines = asyncio.run(record_cases(cases, httpx.AsyncHTTPTransport, recorded_at))
            RECORDINGS.write_text(
                "".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8"
            )
            tokens = sum(line["response"]["usage"]["total_tokens"] for line in lines)
            print(f"Saved {len(lines)} replies, {tokens} tokens. Next: make eval")
            return
        text = replay_results()
    except RunFailed as error:
        raise SystemExit(str(error)) from error
    RESULTS.write_text(text, encoding="utf-8")
    print(text)
    print(f"Wrote eval/{RESULTS.name}")


if __name__ == "__main__":
    main()
