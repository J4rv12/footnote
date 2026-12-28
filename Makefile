.PHONY: setup run test lint index eval eval-record

PY := .venv/bin/python

setup:
	uv venv --python 3.12
	uv pip install --python $(PY) -r requirements-dev.txt

run:
	$(PY) -m uvicorn app.main:app --reload --port 8000

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

# Billed: one Voyage call per 1,000 chunks. Commit everything it writes.
index:
	$(PY) -m scripts.build_index

# Offline and free: replays eval/recordings.jsonl. The placeholder keys are
# there because config refuses to load without them; nothing is sent.
eval:
	ANTHROPIC_API_KEY=offline VOYAGE_API_KEY=offline $(PY) -m eval.run_eval

# Billed: one small Voyage call per question. Replaces eval/recordings.jsonl.
eval-record:
	$(PY) -m eval.run_eval --record
