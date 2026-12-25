# Local NLP Evaluation

A lightweight pytest project for evaluating sentiment, question answering,
extraction, summaries, and embeddings with local Ollama models through its
OpenAI-compatible API.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen3.5:4b
ollama pull nomic-embed-text
pytest -v
```

The default local settings are in `.env`. Copy `.env.example` to `.env` to
restore them. Ollama must be running at `http://localhost:11434`.
