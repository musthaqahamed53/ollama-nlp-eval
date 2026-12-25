# Local NLP Evaluation

A lightweight pytest project for evaluating sentiment, question answering,
extraction, summaries, and embeddings with local Ollama models through its
OpenAI-compatible API.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
test -f .env || cp .env.example .env
ollama pull qwen3.5:4b
ollama pull nomic-embed-text
pytest -v
```

Ollama must be running at `http://localhost:11434`. Edit `.env` with your
Redis Cloud URL, replacing the placeholders in `REDIS_URL` with your database
credentials and endpoint. Keep `.env` private; it is gitignored.

```dotenv
REDIS_URL=redis://default:<password>@<host>:<port>
REDIS_CACHE=true
CACHE_TTL_SECONDS=604800
```

Redis caching is enabled when `REDIS_CACHE` is `true`, `1`, or `yes` and a
`REDIS_URL` is configured. Chat responses and embeddings are cached for seven
days. Cache keys are based on the exact model and input, so only identical
requests are reused. If Redis is unavailable, evaluations continue using
Ollama without caching.

Check the Redis connection without printing the URL or credentials:

```bash
python - <<'PY'
from dotenv import dotenv_values
import redis

client = redis.Redis.from_url(
    dotenv_values(".env")["REDIS_URL"],
    decode_responses=True,
    socket_timeout=2,
    protocol=2,
)
print("Redis:", "connected" if client.ping() else "unavailable")
PY
```

The pytest summary reports total run time and Redis cache hits, misses, writes,
and errors. A cache hit avoids Ollama generation, but still incurs Redis
network latency; choose a Redis region close to the machine running pytest.
To bypass Redis and force fresh Ollama evaluations:

```bash
REDIS_CACHE=false pytest -v
```

The optional `record_eval_run(run_name, metrics)` helper stores a compact
evaluation summary in Redis for 30 days when Redis is enabled and available.
