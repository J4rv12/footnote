"""Every environment variable this service reads, typed and in one place.

`os.getenv` anywhere else in `app/` is a review rejection. The point is that
one file tells you everything the service needs to boot.

Each tunable arrives with the unit that first reads it. A setting nothing
reads is untested, and one whose value nobody has measured yet is a guess.
"""

from functools import lru_cache
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class TokenPrices(BaseModel):
    """USD per million tokens, for one tier of one model."""

    model_config = ConfigDict(frozen=True)

    input: float
    output: float
    cache_read: float
    cache_write: float  # The 5-minute cache. A 1-hour write costs 2x input.


class Settings(BaseSettings):
    """Runtime configuration, read from the environment and `.env`.

    Secrets have no defaults: a missing one must stop the process at boot
    rather than surface as a 500 on the first real question.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # Render injects PORT and friends; not our business.
        # A rejected value is otherwise quoted in the error, and the error goes
        # to Render's deploy log. A real key with a stray character would be
        # published there in full.
        hide_input_in_errors=True,
    )

    # --- Secrets. No defaults, ever. ---
    # Both providers check the key on the first call. min_length only stops an
    # empty line in .env (`VOYAGE_API_KEY=`), which reads as "", a valid str,
    # from booting a service whose every question then fails with a 401.
    anthropic_api_key: str = Field(min_length=1)
    voyage_api_key: str = Field(min_length=1)

    # --- Operational settings. Not secret, so defaults are safe here. ---
    # Pinned here and never at call sites (CLAUDE.md section 4). Changing
    # either changes every recorded request, so `make eval` fails until
    # `make eval-record` is rerun.
    anthropic_model: str = "claude-haiku-5-5"
    voyage_model: str = "voyage-4"
    log_level: str = "INFO"

    # --- Embeddings (U08). ---
    voyage_base_url: str = "https://api.voyageai.com/v1"
    # voyage-4 accepts 256, 512, 1024 (its default) or 2048; anything else is
    # a 400 from Voyage, which `make index` reports. Changing it changes every
    # vector, so the manifest records it and the index must be rebuilt.
    # 1024 keeps the handbook index under 1 MB; U09 decides whether the
    # largest eval corpus needs 512 to stay under the 20 MB limit.
    voyage_output_dimension: int = Field(default=1024, gt=0)
    # Measured in U08 from a laptop: one-question calls took 0.5 to 1.4 s, and
    # the first call of the session 4.9 s. Twice the slowest. Past this, /ask
    # is better served by keyword search than by waiting. U09: all 167 handbook
    # chunks in one call took 3.4 s.
    voyage_timeout_seconds: float = Field(default=10.0, gt=0)

    # --- Chunking (U06). Changing either changes every chunk, so the index
    # manifest records both and `make index` must be rerun. ---
    # Above the longest handbook section (116 words, measured in U06), so
    # every section is exactly one chunk. gt=0 because 0 would split forever.
    max_chunk_words: int = Field(default=200, gt=0)
    # The edition whose chunks carry is_current=True (corpus/README.md).
    current_edition: str = "2026-27"

    # --- Keyword search (U12). The textbook defaults, not yet tuned. ---
    # k1: how fast repeats of a word stop adding score. 0 counts a word once
    # however often it appears; higher keeps rewarding repeats for longer.
    bm25_k1: float = Field(default=1.5, ge=0)
    # b: how much a long chunk is penalised. 0 ignores length, 1 scales fully
    # by it. Outside 0..1 the formula stops meaning anything.
    bm25_b: float = Field(default=0.75, ge=0, le=1)

    # --- Fusion (U13). ---
    # How much rank 1 beats rank 10. Small values let the top of each list
    # dominate; 60 is the value from the RRF paper and is not tuned here.
    rrf_k: int = Field(default=60, gt=0)
    # How many chunks each retriever passes to fusion. A chunk ranked 21st by
    # both never reaches the top 5, and fusion on 20 of 130 is free.
    candidate_k: int = Field(default=20, gt=0)
    # Chunks sent to Claude. Invariant 6 caps this at 5.
    top_k: int = Field(default=5, gt=0, le=5)
    # Invariant 6's bound on the handbook text in one request. Nothing cuts
    # text to fit: `_context_fits` below refuses to boot if the chunk settings
    # could exceed it.
    max_context_words: int = Field(default=1000, gt=0)

    # --- The Claude call (U16). ---
    # How much Haiku thinks before it answers. Thinking is billed as output.
    anthropic_effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"
    # Includes thinking. A cut-off reply is broken JSON and costs a retry, so
    # this leaves headroom over the few hundred tokens an answer needs.
    anthropic_max_tokens: int = Field(default=4096, gt=0)
    # Upper bound on one /ask request's input, for the spend ledger's worst
    # case. Measured in U16: 3,473 tokens for five 200-word chunks and a
    # 500-character question. Re-measure when the prompt or context changes.
    anthropic_max_input_tokens: int = Field(default=4000, gt=0)
    # Per attempt, so a question waits at most twice this before it falls back
    # to the passages. The SDK's own default is ten minutes. The one call timed
    # in U16 took 2.3 s; the eval's p95 (U24) decides whether this can drop.
    anthropic_timeout_seconds: float = Field(default=20.0, gt=0)
    # Invariant 6: one call and at most one retry, both billed.
    llm_max_attempts: int = Field(default=2, ge=1, le=2)

    # List prices of the pinned model, checked 2026-12-29. Change them with the
    # model, or the ledger counts the wrong dollars. A prompt over the
    # threshold, cached tokens included, pays the long prices for everything.
    # Only the eval's full-context mode gets there; /ask never does.
    anthropic_prices: TokenPrices = TokenPrices(
        input=0.10, output=0.50, cache_read=0.01, cache_write=0.125
    )
    anthropic_long_prices: TokenPrices = TokenPrices(
        input=0.50, output=2.50, cache_read=0.05, cache_write=0.625
    )
    anthropic_long_prompt_tokens: int = 100_000

    # Per process: a restart, a deploy or a sleep starts the day at zero. The
    # hard limit is the monthly one on Footnote's Console workspace. 0 turns
    # Claude off.
    daily_spend_cap_usd: float = Field(default=0.50, ge=0)

    # --- /ask (U19). ---
    # Per IP, in any rolling hour. The demo's three scenarios and a few
    # questions of your own fit in 10. 0 refuses everyone.
    ask_rate_limit_per_hour: int = Field(default=10, ge=0)
    # `anthropic_max_input_tokens` was measured with a question this long, so
    # a longer one could cost more than the ledger charges. Re-measure before
    # raising the 500.
    max_question_chars: int = Field(default=500, gt=0, le=500)

    @model_validator(mode="after")
    def _context_fits(self) -> Self:
        """Refuse settings that could send Claude more than `max_context_words`.

        A single paragraph over `max_chunk_words` is never cut, so it could
        still exceed this. tests/test_config.py checks the committed index.
        """
        if self.top_k * self.max_chunk_words > self.max_context_words:
            raise ValueError("top_k * max_chunk_words is over max_context_words")
        return self


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings, built once and cached.

    Raises `pydantic.ValidationError` on the first call if a required
    variable is missing or cannot be coerced to its declared type. Call it
    during app startup so that failure happens at boot, not mid-request.

    Tests override configuration by setting environment variables and then
    calling `get_settings.cache_clear()`.
    """
    return Settings()
