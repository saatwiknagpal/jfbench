from __future__ import annotations

import run_canary as canary


def test_prior_request_contract_is_exact() -> None:
    prior = {
        **canary.NO_THINKING_REQUEST,
        "model": "SakanaAI/Namazu-NVFP4-W4A16",
    }
    assert canary.sha256_bytes(canary.canonical_json_bytes(prior)) == (
        "32c8b9588f0731c4c0a28cc3282808b1380ee6ede622c4363af2cc9e6f6bca85"
    )


def test_no_thinking_contract_fails_closed() -> None:
    good = {
        "http_status": 200,
        "model": canary.MODEL_NAME,
        "finish_reason": "stop",
        "content": "Tokyo | 56",
        "reasoning_content": None,
        "reasoning_tokens": 0,
    }
    assert canary.evaluate_no_thinking(good) == (True, [])
    for key, bad_value in (
        ("http_status", 500),
        ("model", "wrong"),
        ("finish_reason", "length"),
        ("content", "Tokyo"),
        ("reasoning_content", "hidden reasoning"),
        ("reasoning_tokens", 1),
    ):
        bad = {**good, key: bad_value}
        assert canary.evaluate_no_thinking(bad)[0] is False


def test_thinking_boundary_and_final_content_contract() -> None:
    good = {
        "http_status": 200,
        "model": canary.MODEL_NAME,
        "finish_reason": "stop",
        "content": "42",
        "reasoning_content": "19+23 is 42.",
    }
    assert canary.evaluate_thinking(good) == (True, [])
    assert canary.evaluate_thinking({**good, "reasoning_content": ""})[0] is False
    assert canary.evaluate_thinking({**good, "content": "<think>x</think>42"})[0] is False
