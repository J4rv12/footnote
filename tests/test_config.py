"""Boot-time checks on the secrets.

Each test builds a fresh `Settings` rather than going through `get_settings`,
whose cached instance the rest of the suite shares. `_env_file=None` keeps a
developer's real `.env` out of it; the environment conftest.py set up supplies
every other required value.
"""

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.index import CORPUS_DIR, INDEX_DIR, load_index


def build(monkeypatch: pytest.MonkeyPatch, **env: str) -> Settings:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    return Settings(_env_file=None)


@pytest.mark.parametrize("name", ["ANTHROPIC_API_KEY", "VOYAGE_API_KEY"])
def test_empty_secret_fails_at_boot(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """An empty line in .env or Render reads as "", which is a valid str."""
    with pytest.raises(ValidationError):
        build(monkeypatch, **{name: ""})


@pytest.mark.parametrize("name", ["ANTHROPIC_API_KEY", "VOYAGE_API_KEY"])
def test_missing_secret_fails_at_boot(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """A key forgotten in Render's dashboard must fail the deploy, not the first question."""
    monkeypatch.delenv(name)

    with pytest.raises(ValidationError) as excinfo:
        build(monkeypatch)

    assert name.lower() in str(excinfo.value)


def test_chunk_settings_over_the_context_bound_fail_at_boot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invariant 6. The defaults, 5 chunks of 200 words, are exactly at the bound."""
    with pytest.raises(ValidationError, match="max_context_words"):
        build(monkeypatch, MAX_CHUNK_WORDS="201")


def test_the_longest_chunks_in_the_index_fit_the_context_bound() -> None:
    """The boot check trusts `max_chunk_words`, which one long paragraph can exceed."""
    settings = Settings(_env_file=None)
    index = load_index(INDEX_DIR, CORPUS_DIR, settings)

    longest = sorted((len(chunk.text.split()) for chunk in index.chunks), reverse=True)

    assert sum(longest[: settings.top_k]) <= settings.max_context_words
