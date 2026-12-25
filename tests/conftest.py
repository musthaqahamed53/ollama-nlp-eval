"""Shared fixtures for local NLP evaluation tests."""

import json
import time
from pathlib import Path

import pytest

from src import nlp_client

_RUN_START_TIME = pytest.StashKey[float]()


def pytest_sessionstart(session: pytest.Session) -> None:
    session.config.stash[_RUN_START_TIME] = time.perf_counter()


def pytest_terminal_summary(terminalreporter, config) -> None:
    elapsed = time.perf_counter() - config.stash[_RUN_START_TIME]
    terminalreporter.write_sep("=", f"Total evaluation run time: {elapsed:.2f}s")
    if nlp_client.redis_client is None:
        cache_summary = "Redis cache: disabled or unavailable"
    else:
        stats = nlp_client._CACHE_STATS
        cache_summary = (
            "Redis cache: connected | "
            f"hits={stats['hits']} misses={stats['misses']} "
            f"writes={stats['writes']} read_errors={stats['read_errors']} "
            f"write_errors={stats['write_errors']}"
        )
    terminalreporter.write_sep("=", cache_summary)


@pytest.fixture(scope="session")
def eval_cases() -> list[dict]:
    """Load golden evaluation rows from the project JSONL dataset."""
    dataset_path = Path(__file__).resolve().parents[1] / "data" / "eval_cases.jsonl"
    with dataset_path.open(encoding="utf-8") as dataset_file:
        return [json.loads(line) for line in dataset_file if line.strip()]
