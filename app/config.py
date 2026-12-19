"""Every environment variable this service reads, typed and in one place.

`os.getenv` anywhere else in `app/` is a review rejection. The point is that
one file tells you everything the service needs to boot.

Each tunable arrives with the unit that first reads it. A setting nothing
reads is untested, and one whose value nobody has measured yet is a guess.
"""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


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
