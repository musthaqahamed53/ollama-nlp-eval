"""Focused tests for optional Redis-backed NLP response caching."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src import nlp_client


class FakeRedis:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.ttls: dict[str, int] = {}

    def get(self, key: str) -> str | None:
        return self.values.get(key)

    def set(self, key: str, value: str, ex: int) -> None:
        self.values[key] = value
        self.ttls[key] = ex


@pytest.fixture(autouse=True)
def preserve_cache_stats():
    stats = nlp_client._CACHE_STATS.copy()
    yield
    nlp_client._CACHE_STATS.clear()
    nlp_client._CACHE_STATS.update(stats)


def test_chat_caches_nonempty_result_and_returns_zero_latency_on_hit(
    monkeypatch,
) -> None:
    redis_client = FakeRedis()
    create_completion = Mock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=" answer "))]
        )
    )
    monkeypatch.setattr(nlp_client, "redis_client", redis_client)
    monkeypatch.setattr(
        nlp_client,
        "client",
        SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=create_completion)
            )
        ),
    )

    first = nlp_client.chat("system", "user")
    second = nlp_client.chat("system", "user")

    assert first[0] == second[0] == "answer"
    assert first[1] >= 0
    assert second[1] == 0.0
    assert create_completion.call_count == 1
    assert next(iter(redis_client.ttls.values())) == nlp_client.CACHE_TTL_SECONDS
    assert nlp_client._CACHE_STATS["hits"] == 1
    assert nlp_client._CACHE_STATS["misses"] == 1
    assert nlp_client._CACHE_STATS["writes"] == 1


def test_embedding_cache_round_trips_float32(monkeypatch) -> None:
    redis_client = FakeRedis()
    create_embedding = Mock(
        return_value=SimpleNamespace(
            data=[SimpleNamespace(embedding=[0.25, 0.75])]
        )
    )
    monkeypatch.setattr(nlp_client, "redis_client", redis_client)
    monkeypatch.setattr(
        nlp_client,
        "client",
        SimpleNamespace(
            embeddings=SimpleNamespace(create=create_embedding)
        ),
    )

    first = nlp_client.embed("text")
    second = nlp_client.embed("text")

    assert first.dtype == second.dtype == np.float32
    np.testing.assert_array_equal(first, second)
    assert create_embedding.call_count == 1
    assert json.loads(next(iter(redis_client.values.values()))) == [0.25, 0.75]


def test_redis_errors_fail_open_for_chat(monkeypatch) -> None:
    redis_client = Mock()
    redis_client.get.side_effect = OSError("unavailable")
    redis_client.set.side_effect = OSError("unavailable")
    create_completion = Mock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))]
        )
    )
    monkeypatch.setattr(nlp_client, "redis_client", redis_client)
    monkeypatch.setattr(
        nlp_client,
        "client",
        SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=create_completion)
            )
        ),
    )

    response, _ = nlp_client.chat("system", "user")

    assert response == "answer"
    create_completion.assert_called_once()


def test_record_eval_run_stores_compact_summary_for_30_days(monkeypatch) -> None:
    redis_client = FakeRedis()
    monkeypatch.setattr(nlp_client, "redis_client", redis_client)

    nlp_client.record_eval_run("nightly", {"accuracy": 0.9, "cases": 10})

    key, value = next(iter(redis_client.values.items()))
    assert key == "nlp_eval:run:nightly"
    assert json.loads(value) == {"accuracy": 0.9, "cases": 10}
    assert " " not in value
    assert redis_client.ttls[key] == 30 * 24 * 60 * 60
