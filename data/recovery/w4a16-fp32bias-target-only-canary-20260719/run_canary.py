"""Fail-closed semantic canary for the isolated W4A16 FP32-bias endpoint.

The runner never deploys anything.  It first replays the exact prior
no-thinking prompt twice.  A failure in either replay writes a FAIL seal and
prevents the thinking probe from running.  Only two passing replays unlock one
deterministic reasoning-boundary/final-content probe.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from datetime import timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import traceback
from typing import Any
import urllib.error
import urllib.request


ROOT = Path(__file__).resolve().parent
MODEL_NAME = "SakanaAI/Namazu-NVFP4-W4A16-FP32Bias-TargetOnly"
NO_THINKING_EXPECTED = "Tokyo | 56"
THINKING_EXPECTED = "42"
REQUEST_TIMEOUT_SECONDS = 180

NO_THINKING_REQUEST = {
    "model": MODEL_NAME,
    "messages": [
        {
            "role": "user",
            "content": (
                'Output exactly the capital of Japan, then " | ", then the value '
                "of 7×8. Output nothing else."
            ),
        }
    ],
    "max_tokens": 64,
    "temperature": 0,
    "top_p": 1,
    "seed": 42,
    "reasoning_effort": "none",
    "chat_template_kwargs": {"thinking": False},
    "stream": False,
}

THINKING_REQUEST = {
    "model": MODEL_NAME,
    "messages": [
        {
            "role": "user",
            "content": (
                "Compute 19+23. Think briefly, then put exactly 42 in the final "
                "answer and nothing else."
            ),
        }
    ],
    "max_tokens": 256,
    "temperature": 0,
    "top_p": 1,
    "seed": 42,
    "reasoning_effort": "medium",
    "chat_template_kwargs": {"thinking": True},
    "stream": False,
}


class CanaryFailure(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def pretty_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write(path: Path, value: bytes) -> None:
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_json(path: Path, value: Any) -> None:
    atomic_write(path, pretty_json_bytes(value))


def parse_chat_response(status: int, raw: bytes) -> dict[str, Any]:
    parsed = json.loads(raw.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise CanaryFailure("response JSON is not an object")
    choices = parsed.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise CanaryFailure("response must have exactly one choice")
    choice = choices[0]
    message = choice.get("message") if isinstance(choice, dict) else None
    if not isinstance(message, dict):
        raise CanaryFailure("response message is absent")
    usage = parsed.get("usage") if isinstance(parsed.get("usage"), dict) else {}
    return {
        "http_status": status,
        "model": parsed.get("model"),
        "finish_reason": choice.get("finish_reason"),
        "content": message.get("content"),
        "reasoning_content": message.get("reasoning_content"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": usage.get("reasoning_tokens"),
    }


def evaluate_no_thinking(summary: dict[str, Any]) -> tuple[bool, list[str]]:
    failures: list[str] = []
    if summary.get("http_status") != 200:
        failures.append("HTTP status is not 200")
    if summary.get("model") != MODEL_NAME:
        failures.append("served model identity drift")
    content = summary.get("content")
    if not isinstance(content, str) or content.strip() != NO_THINKING_EXPECTED:
        failures.append("final content is not exactly Tokyo | 56")
    if summary.get("reasoning_content") not in (None, ""):
        failures.append("reasoning_content is nonempty with thinking disabled")
    if summary.get("finish_reason") != "stop":
        failures.append("finish_reason is not stop")
    reasoning_tokens = summary.get("reasoning_tokens")
    if reasoning_tokens not in (None, 0):
        failures.append("reasoning_tokens is nonzero with thinking disabled")
    return not failures, failures


def evaluate_thinking(summary: dict[str, Any]) -> tuple[bool, list[str]]:
    failures: list[str] = []
    if summary.get("http_status") != 200:
        failures.append("HTTP status is not 200")
    if summary.get("model") != MODEL_NAME:
        failures.append("served model identity drift")
    content = summary.get("content")
    reasoning = summary.get("reasoning_content")
    if not isinstance(reasoning, str) or not reasoning.strip():
        failures.append("reasoning_content is empty")
    if not isinstance(content, str) or content.strip() != THINKING_EXPECTED:
        failures.append("final content is not exactly 42")
    if isinstance(content, str) and ("<think>" in content or "</think>" in content):
        failures.append("thinking markup leaked into final content")
    if summary.get("finish_reason") != "stop":
        failures.append("finish_reason is not stop")
    return not failures, failures


def http_call(
    endpoint: str, method: str, route: str, body: bytes | None = None
) -> tuple[int, dict[str, str], bytes, float]:
    headers = {"accept": "application/json"}
    if body is not None:
        headers["content-type"] = "application/json"
    request = urllib.request.Request(
        endpoint.rstrip("/") + route, data=body, headers=headers, method=method
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            status = int(response.status)
            response_headers = dict(response.headers.items())
            raw = response.read()
    except urllib.error.HTTPError as exc:
        status = int(exc.code)
        response_headers = dict(exc.headers.items())
        raw = exc.read()
    return status, response_headers, raw, time.monotonic() - started


def persist_call(
    run_dir: Path,
    label: str,
    endpoint: str,
    request_value: dict[str, Any],
) -> dict[str, Any]:
    case_dir = run_dir / label
    case_dir.mkdir()
    request_body = canonical_json_bytes(request_value)
    atomic_write(case_dir / "request.body", request_body)
    started = utc_now()
    status, headers, response_body, elapsed = http_call(
        endpoint, "POST", "/v1/chat/completions", request_body
    )
    ended = utc_now()
    atomic_write(case_dir / "response.body", response_body)
    try:
        summary = parse_chat_response(status, response_body)
        parse_failure = None
    except Exception as exc:
        summary = {"http_status": status}
        parse_failure = f"{type(exc).__name__}: {exc}"
    record = {
        "schema_version": 1,
        "label": label,
        "started_at_utc": started,
        "ended_at_utc": ended,
        "elapsed_seconds": elapsed,
        "request_sha256": sha256_bytes(request_body),
        "response_sha256": sha256_bytes(response_body),
        "response_headers": headers,
        "parse_failure": parse_failure,
        "summary": summary,
    }
    atomic_json(case_dir / "record.json", record)
    return record


def write_sums(run_dir: Path) -> None:
    paths = sorted(
        path
        for path in run_dir.rglob("*")
        if path.is_file() and path.name != "SHA256SUMS"
    )
    lines = [f"{sha256_file(path)}  {path.relative_to(run_dir)}" for path in paths]
    atomic_write(run_dir / "SHA256SUMS", ("\n".join(lines) + "\n").encode("utf-8"))


def seal(
    run_dir: Path,
    success: bool,
    stage: str,
    records: list[dict[str, Any]],
    reason: str,
) -> None:
    seal_name = "_COMPLETE.json" if success else "_FAILED.json"
    value = {
        "schema_version": 1,
        "status": "PASS" if success else "FAIL",
        "decision": "PROCEED_TO_PAIRED_200" if success else "STOP_NO_BENCHMARK",
        "stage": stage,
        "reason": reason,
        "completed_at_utc": utc_now(),
        "model": MODEL_NAME,
        "request_response_hashes": [
            {
                "label": record["label"],
                "request_sha256": record["request_sha256"],
                "response_sha256": record["response_sha256"],
            }
            for record in records
        ],
    }
    atomic_json(run_dir / seal_name, value)
    write_sums(run_dir)


def validate_endpoint_identity(run_dir: Path, endpoint: str) -> None:
    status, _, body, _ = http_call(endpoint, "GET", "/health")
    if status != 200:
        raise CanaryFailure(f"health status={status}")
    status, _, body, _ = http_call(endpoint, "GET", "/v1/models")
    if status != 200:
        raise CanaryFailure(f"models status={status}")
    atomic_write(run_dir / "models.response.body", body)
    parsed = json.loads(body.decode("utf-8"))
    ids = [item.get("id") for item in parsed.get("data", []) if isinstance(item, dict)]
    if ids != [MODEL_NAME]:
        raise CanaryFailure(f"served model IDs drift: {ids!r}")


def make_run_dir(output_dir: str | None) -> Path:
    if output_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        candidate = ROOT / "runs" / stamp
    else:
        candidate = Path(output_dir).resolve()
    root = ROOT.resolve()
    if root not in candidate.parents:
        raise CanaryFailure(f"output directory must be below {root}")
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def run(endpoint: str, output_dir: str | None) -> int:
    run_dir = make_run_dir(output_dir)
    records: list[dict[str, Any]] = []
    try:
        validate_endpoint_identity(run_dir, endpoint)
        outcomes: list[tuple[bool, list[str]]] = []
        for attempt in (1, 2):
            record = persist_call(
                run_dir, f"no-thinking-{attempt}", endpoint, NO_THINKING_REQUEST
            )
            records.append(record)
            if record["parse_failure"] is not None:
                outcomes.append((False, [record["parse_failure"]]))
            else:
                outcomes.append(evaluate_no_thinking(record["summary"]))
        if not all(passed for passed, _ in outcomes):
            failures = [
                f"run {index}: {', '.join(messages)}"
                for index, (passed, messages) in enumerate(outcomes, start=1)
                if not passed
            ]
            seal(
                run_dir,
                False,
                "no-thinking-replay",
                records,
                "; ".join(failures),
            )
            print(f"CANARY_FAIL run_dir={run_dir} stage=no-thinking-replay")
            return 1

        thinking = persist_call(
            run_dir, "thinking-boundary-final", endpoint, THINKING_REQUEST
        )
        records.append(thinking)
        if thinking["parse_failure"] is not None:
            passed, failures = False, [thinking["parse_failure"]]
        else:
            passed, failures = evaluate_thinking(thinking["summary"])
        if not passed:
            seal(
                run_dir,
                False,
                "thinking-boundary-final",
                records,
                "; ".join(failures),
            )
            print(f"CANARY_FAIL run_dir={run_dir} stage=thinking-boundary-final")
            return 1
        seal(
            run_dir,
            True,
            "complete",
            records,
            "both exact no-thinking replays and the thinking boundary/final-content probe passed",
        )
        print(f"CANARY_PASS run_dir={run_dir}")
        return 0
    except Exception as exc:
        atomic_json(
            run_dir / "exception.json",
            {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
                "recorded_at_utc": utc_now(),
            },
        )
        seal(run_dir, False, "exception", records, f"{type(exc).__name__}: {exc}")
        print(f"CANARY_FAIL run_dir={run_dir} stage=exception")
        return 1


def self_test() -> int:
    no_thinking = {
        "http_status": 200,
        "model": MODEL_NAME,
        "finish_reason": "stop",
        "content": "Tokyo | 56",
        "reasoning_content": None,
        "reasoning_tokens": 0,
    }
    thinking = {
        "http_status": 200,
        "model": MODEL_NAME,
        "finish_reason": "stop",
        "content": "42",
        "reasoning_content": "19+23 equals 42.",
        "reasoning_tokens": 8,
    }
    assert evaluate_no_thinking(no_thinking) == (True, [])
    assert evaluate_thinking(thinking) == (True, [])
    no_thinking["content"] = "Tokyo | 55"
    assert evaluate_no_thinking(no_thinking)[0] is False
    thinking["content"] = "<think>x</think>42"
    assert evaluate_thinking(thinking)[0] is False
    prior_body = canonical_json_bytes(
        {**NO_THINKING_REQUEST, "model": "SakanaAI/Namazu-NVFP4-W4A16"}
    )
    assert sha256_bytes(prior_body) == (
        "32c8b9588f0731c4c0a28cc3282808b1380ee6ede622c4363af2cc9e6f6bca85"
    )
    print("CANARY_SELF_TEST_PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint")
    parser.add_argument("--output-dir")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        if args.endpoint or args.output_dir:
            parser.error("--self-test cannot be combined with endpoint/output arguments")
        return self_test()
    if not args.endpoint:
        parser.error("--endpoint is required unless --self-test is used")
    return run(args.endpoint, args.output_dir)


if __name__ == "__main__":
    raise SystemExit(main())
