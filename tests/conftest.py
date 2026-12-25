"""Shared fixtures for local NLP evaluation tests."""

import json
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def eval_cases() -> list[dict]:
    """Load golden evaluation rows from the project JSONL dataset."""
    dataset_path = Path(__file__).resolve().parents[1] / "data" / "eval_cases.jsonl"
    with dataset_path.open(encoding="utf-8") as dataset_file:
        return [json.loads(line) for line in dataset_file if line.strip()]
