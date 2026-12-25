"""End-to-end evaluation tests using local Ollama models."""

import json

from src.nlp_client import (
    chat,
    cosine_similarity,
    embed,
    judge_faithfulness,
)


def test_sentiment_classification(eval_cases: list[dict]) -> None:
    """Check single-label sentiment predictions and their latency."""
    sentiment_cases = [case for case in eval_cases if case["task"] == "sentiment"]
    correct = 0
    allowed_labels = {"positive", "negative", "neutral"}

    for case in sentiment_cases:
        prediction, latency_ms = chat(
            "Classify the sentiment of the text. Reply with exactly one word: "
            "positive, negative, or neutral.",
            case["text"],
        )
        prediction = prediction.strip().lower()
        assert latency_ms < 15000, f"{case['id']} took {latency_ms:.0f} ms"
        assert prediction in allowed_labels, (
            f"{case['id']} returned an invalid label: {prediction!r}"
        )
        correct += prediction == case["expected_label"]

    accuracy = correct / len(sentiment_cases)
    assert accuracy >= 0.67, f"Sentiment accuracy was {accuracy:.2%}"


def test_structured_extraction_schema(eval_cases: list[dict]) -> None:
    """Check that extracted JSON includes every required non-empty field."""
    case = next(case for case in eval_cases if case["task"] == "extract")
    keys = case["expected_keys"]
    response, _ = chat(
        "Extract the requested information from the text. Return a JSON object "
        "with the requested keys and string values only. Use an empty string "
        "when a value cannot be found.",
        f"Text: {case['text']}\nRequired keys: {json.dumps(keys)}",
        json_mode=True,
    )
    extracted = json.loads(response)

    assert isinstance(extracted, dict), "Extraction response must be a JSON object"
    for key in keys:
        assert key in extracted, f"Missing required key: {key}"
        assert isinstance(extracted[key], str) and extracted[key].strip(), (
            f"Required key {key!r} must have a non-empty string value"
        )


def test_question_answering_grounding(eval_cases: list[dict]) -> None:
    """Check question answers for factual grounding and abstention."""
    qa_cases = [
        case for case in eval_cases if case["task"] == "question_answering"
    ]
    assert qa_cases, "No question-answering cases found in the evaluation dataset"

    for case in qa_cases:
        answer, latency_ms = chat(
            "Answer the question using only the provided context. Be concise, "
            "preserve relevant dates, times, amounts, and conditions, and do not "
            "add unsupported details.",
            f"Context:\n{case['context']}\n\nQuestion:\n{case['question']}",
        )
        assert latency_ms < 15000, f"{case['id']} took {latency_ms:.0f} ms"
        normalized_answer = answer.casefold()
        assert normalized_answer, f"{case['id']} returned an empty answer"
        if case.get("answerable", True):
            for fact in case["expected_facts"]:
                assert fact.casefold() in normalized_answer, (
                    f"{case['id']} answer omitted {fact!r}: {answer}"
                )
        else:
            abstention_phrases = (
                "not provided",
                "not specified",
                "not mentioned",
                "not listed",
                "not given",
                "not stated",
                "does not provide",
                "doesn't provide",
                "does not list",
                "doesn't list",
                "does not mention",
                "doesn't mention",
                "cannot determine",
                "can't determine",
                "unable to determine",
                "no phone number",
                "no telephone number",
                "no telephone contact",
            )
            assert any(
                phrase in normalized_answer for phrase in abstention_phrases
            ), f"{case['id']} should abstain instead of inventing a phone number: {answer}"


def test_summary_semantic_similarity(eval_cases: list[dict]) -> None:
    """Check that a concise summary is semantically close to its reference."""
    case = next(case for case in eval_cases if case["task"] == "summary")
    summary, _ = chat(
        "Summarize the source in one concise sentence. Preserve every number "
        "and its associated unit or business condition.",
        case["text"],
    )
    similarity = cosine_similarity(embed(summary), embed(case["reference"]))

    assert similarity >= 0.75, (
        f"Summary similarity was {similarity:.3f}; summary: {summary}"
    )


def test_summary_faithfulness_judge(eval_cases: list[dict]) -> None:
    """Check that the summary judge returns a high faithfulness score."""
    case = next(case for case in eval_cases if case["task"] == "summary")
    summary, _ = chat(
        "Summarize the source in one concise sentence. Preserve every number "
        "and its associated unit or business condition.",
        case["text"],
    )
    result = judge_faithfulness(case["text"], summary)
    reason = result.get("reason", "")

    assert isinstance(result["score"], int), f"Invalid score; reason: {reason}"
    assert result["score"] >= 4, f"Faithfulness score was {result['score']}; {reason}"
