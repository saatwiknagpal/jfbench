#!/usr/bin/env python3
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiohttp
import zstandard as zstd


OUT_DIR = Path(__file__).resolve().parent
FROZEN = Path(
    "/home/ec2-user/code/namazu_quality/jfbench/data/"
    "jfbench_frozen_v3_seed42/test.jsonl.zst"
)
SNAPSHOT = Path(
    "/home/ec2-user/code/namazu_quality/jfbench/data/recovery/"
    "bf16-n1-pid2517784-20260717T095731.163729Z.json"
)
FROZEN_SHA256 = "fa28dca73559e5920774c51b448cb2313456e35890a43e4b243c869ce877967b"
PROMPT_LIST_SHA256 = "7e04261132142704fb8b668887a5542f31d594da7a8d4c403edd9f690a65b6d1"
MISSING = (5, 105, 139)
EXPECTED = {
    5: {
        "data_id": "164-AmericanEnglishStyleConstraint",
        "prompt_sha256": "a4696ec8bf1e459059f2e5af6846800c23bc2017bd722d6ffeaacd09967014dc",
    },
    105: {
        "data_id": "60-BritishEnglishStyleConstraint",
        "prompt_sha256": "3d1236d55470fc58619fca942d47f9c4eb17ac53c04e37867cbbe67e09c38a27",
    },
    139: {
        "data_id": "171-AmericanEnglishStyleConstraint",
        "prompt_sha256": "5eec729e5d5eea71eaebba5519420d89b8c3fd4c5ae9377e63135c5dbd19a6a8",
    },
}
BASE_URL = (
    "https://modal-labs-cust-sakana--namazu-bf16-8xb300-jfbench-server."
    "us-west.modal.direct"
)
MODEL = "SakanaAI/Namazu-BF16"
PARAMETERS: dict[str, Any] = {
    "temperature": 0.6,
    "top_p": 0.95,
    "max_tokens": 32000,
    "n": 1,
    "chat_template_kwargs": {"thinking": True},
    "stream": True,
    "stream_options": {"include_usage": True},
}
MAX_ATTEMPTS = 3


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        os.chmod(path, 0o600)
        dir_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_write_json(path: Path, value: Any) -> None:
    payload = (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    atomic_write_bytes(path, payload)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    decompressor = zstd.ZstdDecompressor()
    with FROZEN.open("rb") as raw:
        with decompressor.stream_reader(raw) as reader:
            for raw_line in reader.read().decode("utf-8").splitlines():
                if raw_line.strip():
                    value = json.loads(raw_line)
                    if not isinstance(value, dict):
                        raise TypeError("Frozen row is not an object")
                    rows.append(value)
    return rows


def read_url_json(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=30) as response:
        if response.status != 200:
            raise RuntimeError(f"GET {url} returned HTTP {response.status}")
        value = json.load(response)
    if not isinstance(value, dict):
        raise TypeError(f"GET {url} did not return an object")
    return value


def read_metrics() -> tuple[str, dict[str, float]]:
    with urllib.request.urlopen(f"{BASE_URL}/metrics", timeout=30) as response:
        if response.status != 200:
            raise RuntimeError(f"metrics returned HTTP {response.status}")
        text = response.read().decode("utf-8")
    wanted = {
        "sglang:num_running_reqs": None,
        "sglang:num_queue_reqs": None,
        "sglang:http_requests_active": None,
    }
    values: dict[str, float] = {}
    for line in text.splitlines():
        if line.startswith("sglang:num_running_reqs{") and 'tp_rank="0"' in line:
            values["num_running_reqs_tp0"] = float(line.rsplit(" ", 1)[1])
        elif line.startswith("sglang:num_queue_reqs{") and 'tp_rank="0"' in line:
            values["num_queue_reqs_tp0"] = float(line.rsplit(" ", 1)[1])
        elif (
            line.startswith("sglang:http_requests_active{")
            and 'endpoint="/v1/chat/completions"' in line
        ):
            values["http_chat_requests_active"] = float(line.rsplit(" ", 1)[1])
    return sha256_text(text), values


def preflight() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    os.chmod(OUT_DIR, 0o700)
    actual_frozen_sha = file_sha256(FROZEN)
    if actual_frozen_sha != FROZEN_SHA256:
        raise RuntimeError(
            f"Frozen SHA mismatch: expected {FROZEN_SHA256}, got {actual_frozen_sha}"
        )

    snapshot = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    state = snapshot["state"]
    if state["incomplete_indices"] != list(MISSING):
        raise RuntimeError(
            f"Snapshot missing mask mismatch: {state['incomplete_indices']} != {list(MISSING)}"
        )
    if state["completed_count"] != 197 or state["incomplete_count"] != 3:
        raise RuntimeError("Snapshot completion counts differ from 197/3")
    if snapshot["dataset"]["frozen_file_sha256"] != FROZEN_SHA256:
        raise RuntimeError("Snapshot frozen SHA differs")
    if snapshot["dataset"]["prompt_list_sha256_null_delimited_utf8"] != PROMPT_LIST_SHA256:
        raise RuntimeError("Snapshot prompt-list SHA differs")

    rows = load_rows()
    filtered = [
        row
        for row in rows
        if row.get("prompt_source") == "ifbench"
        and isinstance(row.get("constraints"), list)
        and len(row["constraints"]) == 1
    ]
    if len(filtered) != 200:
        raise RuntimeError(f"Expected 200 frozen n=1 rows, found {len(filtered)}")
    prompts = [str(row.get("prompt") or "") for row in filtered]
    prompt_list_sha = sha256_bytes(b"\0".join(prompt.encode("utf-8") for prompt in prompts))
    if prompt_list_sha != PROMPT_LIST_SHA256:
        raise RuntimeError(
            f"Prompt-list SHA mismatch: expected {PROMPT_LIST_SHA256}, got {prompt_list_sha}"
        )

    verified: list[dict[str, Any]] = []
    for index in MISSING:
        row = filtered[index]
        entry = state["entries"][index]
        prompt = prompts[index]
        actual = {
            "prompt_index": index,
            "data_id": str(row.get("data_id") or row.get("prompt_id") or ""),
            "prompt_sha256": sha256_text(prompt),
        }
        expected = {"prompt_index": index, **EXPECTED[index]}
        if actual != expected:
            raise RuntimeError(f"Frozen identity mismatch at {index}: {actual} != {expected}")
        if entry["completed"] is not False:
            raise RuntimeError(f"Snapshot entry {index} unexpectedly complete")
        if entry["data_id"] != actual["data_id"]:
            raise RuntimeError(f"Snapshot data_id mismatch at {index}")
        if entry["prompt_sha256"] != actual["prompt_sha256"]:
            raise RuntimeError(f"Snapshot prompt SHA mismatch at {index}")
        verified.append(actual)

    models = read_url_json(f"{BASE_URL}/v1/models")
    served_ids = [item.get("id") for item in models.get("data", []) if isinstance(item, dict)]
    if served_ids != [MODEL]:
        raise RuntimeError(f"Endpoint model mismatch: expected {[MODEL]}, got {served_ids}")
    metrics_sha, metric_values = read_metrics()
    running = metric_values.get("num_running_reqs_tp0")
    queued = metric_values.get("num_queue_reqs_tp0")
    if running is None or queued is None:
        raise RuntimeError(f"Required capacity metrics missing: {metric_values}")
    if running + len(MISSING) > 8 or queued != 0:
        raise RuntimeError(
            f"Unsafe capacity for sidecar: running={running}, queued={queued}, sidecar=3, limit=8"
        )

    record = {
        "checked_at_utc": utc_now(),
        "dataset": {
            "frozen_file": str(FROZEN),
            "frozen_file_sha256": actual_frozen_sha,
            "filtered_n1_rows": len(filtered),
            "prompt_list_sha256_null_delimited_utf8": prompt_list_sha,
            "filter": "file order; prompt_source == ifbench; len(constraints) == 1",
        },
        "snapshot": {
            "path": str(SNAPSHOT),
            "sha256": file_sha256(SNAPSHOT),
            "completed_count": state["completed_count"],
            "incomplete_indices": state["incomplete_indices"],
        },
        "verified_missing": verified,
        "endpoint": {
            "base_url": BASE_URL,
            "served_model_ids": served_ids,
            "capacity_limit_from_task": 8,
            "metrics": metric_values,
            "metrics_payload_sha256": metrics_sha,
            "sidecar_concurrency": len(MISSING),
            "capacity_safe": True,
        },
        "request": {
            "model": MODEL,
            "messages": "one user message containing exact frozen prompt",
            **PARAMETERS,
            "seed": None,
        },
        "status": "passed",
    }
    atomic_write_json(OUT_DIR / "preflight.json", record)
    return filtered, record


def safe_headers(headers: aiohttp.typedefs.LooseHeaders) -> dict[str, str]:
    allowed = {
        "content-type",
        "content-length",
        "date",
        "server",
        "x-request-id",
        "modal-request-id",
        "x-modal-request-id",
    }
    return {str(k).lower(): str(v) for k, v in headers.items() if str(k).lower() in allowed}


async def one_attempt(
    session: aiohttp.ClientSession,
    row: dict[str, Any],
    index: int,
    attempt_number: int,
) -> dict[str, Any]:
    prompt = str(row.get("prompt") or "")
    path = OUT_DIR / f"index-{index:03d}-attempt-{attempt_number}.json"
    started_utc = utc_now()
    started_mono = time.monotonic()
    base: dict[str, Any] = {
        "schema": "bf16-n1-sidecar-attempt-v1",
        "prompt_index": index,
        "data_id": EXPECTED[index]["data_id"],
        "prompt_sha256": EXPECTED[index]["prompt_sha256"],
        "attempt_number": attempt_number,
        "started_at_utc": started_utc,
        "request": {"model": MODEL, **PARAMETERS, "seed": None},
        "status": "started",
    }
    atomic_write_json(path, base)

    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    response_meta: dict[str, Any] = {}
    event_count = 0
    choice_event_count = 0
    done_received = False
    first_event_seconds: float | None = None
    status_code: int | None = None
    response_headers: dict[str, str] = {}
    error: dict[str, str] | None = None

    payload: dict[str, Any] = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        **PARAMETERS,
    }
    try:
        async with session.post(f"{BASE_URL}/v1/chat/completions", json=payload) as response:
            status_code = response.status
            response_headers = safe_headers(response.headers)
            if response.status != 200:
                body = await response.text()
                raise RuntimeError(
                    f"HTTP {response.status}: {body[:1000]}"
                )

            buffer = b""
            async for chunk in response.content.iter_any():
                if first_event_seconds is None:
                    first_event_seconds = time.monotonic() - started_mono
                buffer += chunk
                while b"\n" in buffer:
                    raw_line, buffer = buffer.split(b"\n", 1)
                    line = raw_line.decode("utf-8", errors="strict").strip()
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        done_received = True
                        continue
                    event = json.loads(data)
                    if not isinstance(event, dict):
                        raise TypeError("SSE data event is not an object")
                    event_count += 1
                    for key in ("id", "created", "model", "system_fingerprint", "object"):
                        if event.get(key) is not None and key not in response_meta:
                            response_meta[key] = event[key]
                    if isinstance(event.get("usage"), dict):
                        usage = event["usage"]
                    choices = event.get("choices") or []
                    if choices:
                        choice_event_count += 1
                        choice = choices[0]
                        if not isinstance(choice, dict):
                            raise TypeError("Streaming choice is not an object")
                        delta = choice.get("delta") or {}
                        if isinstance(delta, dict):
                            part = delta.get("content")
                            if part is not None:
                                content_parts.append(str(part))
                            reasoning = delta.get("reasoning_content")
                            if reasoning is None:
                                reasoning = delta.get("reasoning")
                            if reasoning is not None:
                                reasoning_parts.append(str(reasoning))
                        if choice.get("finish_reason") is not None:
                            finish_reason = str(choice["finish_reason"])
            if buffer.strip():
                raise RuntimeError("SSE stream ended with an unterminated non-empty line")
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}

    elapsed = time.monotonic() - started_mono
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    delivered = (
        error is None
        and status_code == 200
        and done_received
        and finish_reason is not None
        and choice_event_count > 0
    )
    result = {
        **base,
        "completed_at_utc": utc_now(),
        "elapsed_seconds": elapsed,
        "first_event_seconds": first_event_seconds,
        "http_status": status_code,
        "response_headers": response_headers,
        "status": "successfully_delivered" if delivered else "delivery_failed",
        "successfully_delivered": delivered,
        "stream": {
            "done_received": done_received,
            "event_count": event_count,
            "choice_event_count": choice_event_count,
        },
        "response_metadata": response_meta,
        "finish_reason": finish_reason,
        "usage": usage,
        "content": content,
        "content_sha256": sha256_text(content),
        "jfbench_response": content.strip(),
        "jfbench_response_sha256": sha256_text(content.strip()),
        "reasoning_content": reasoning,
        "reasoning_content_sha256": sha256_text(reasoning),
        "error": error,
    }
    atomic_write_json(path, result)
    return result


async def run_index(
    session: aiohttp.ClientSession,
    row: dict[str, Any],
    index: int,
) -> dict[str, Any] | None:
    attempts: list[dict[str, Any]] = []
    for attempt_number in range(1, MAX_ATTEMPTS + 1):
        result = await one_attempt(session, row, index, attempt_number)
        attempts.append(result)
        if result["successfully_delivered"]:
            selected = {
                "schema": "bf16-n1-sidecar-selected-v1",
                "selection_rule": "first successfully delivered response; no quality inspection",
                "selected_attempt_number": attempt_number,
                "prompt_index": index,
                "data_id": result["data_id"],
                "prompt_sha256": result["prompt_sha256"],
                "response": result["jfbench_response"],
                "response_sha256": result["jfbench_response_sha256"],
                "raw_content_sha256": result["content_sha256"],
                "reasoning_content": result["reasoning_content"],
                "reasoning_content_sha256": result["reasoning_content_sha256"],
                "finish_reason": result["finish_reason"],
                "usage": result["usage"],
                "http_status": result["http_status"],
                "elapsed_seconds": result["elapsed_seconds"],
                "attempt_path": f"index-{index:03d}-attempt-{attempt_number}.json",
                "selected_at_utc": utc_now(),
            }
            atomic_write_json(OUT_DIR / f"index-{index:03d}-selected.json", selected)
            return selected
        if attempt_number < MAX_ATTEMPTS:
            await asyncio.sleep(1)
    return None


def write_final_report(selected: list[dict[str, Any] | None], preflight_record: dict[str, Any]) -> None:
    records = [item for item in selected if item is not None]
    selected_indices = [item["prompt_index"] for item in records]
    safely_recoverable = selected_indices == list(MISSING)
    report = {
        "schema": "bf16-n1-sidecar-report-v1",
        "completed_at_utc": utc_now(),
        "directory": str(OUT_DIR),
        "preflight_status": preflight_record["status"],
        "expected_indices": list(MISSING),
        "selected_indices": selected_indices,
        "all_three_safely_recoverable": safely_recoverable,
        "selected": records,
    }
    atomic_write_json(OUT_DIR / "report.json", report)

    lines = [
        "# BF16 n=1 sidecar recovery report",
        "",
        f"- Completed: `{report['completed_at_utc']}`",
        f"- Directory: `{OUT_DIR}`",
        f"- Preflight: `{preflight_record['status']}`",
        f"- All three safely recoverable: `{str(safely_recoverable).lower()}`",
        "",
        "| Index | Data ID | Prompt SHA256 | Attempt | HTTP | Finish | Prompt tokens | Completion tokens | Seconds |",
        "|---:|---|---|---:|---:|---|---:|---:|---:|",
    ]
    for item in records:
        usage = item.get("usage") or {}
        lines.append(
            f"| {item['prompt_index']} | {item['data_id']} | `{item['prompt_sha256']}` | "
            f"{item['selected_attempt_number']} | {item['http_status']} | {item['finish_reason']} | "
            f"{usage.get('prompt_tokens', '')} | {usage.get('completion_tokens', '')} | "
            f"{item['elapsed_seconds']:.3f} |"
        )
    atomic_write_bytes(OUT_DIR / "REPORT.md", ("\n".join(lines) + "\n").encode("utf-8"))

    manifest_lines: list[str] = []
    for path in sorted(OUT_DIR.iterdir(), key=lambda value: value.name):
        if path.is_file() and path.name != "SHA256SUMS":
            manifest_lines.append(f"{file_sha256(path)}  {path.name}")
    atomic_write_bytes(
        OUT_DIR / "SHA256SUMS", ("\n".join(manifest_lines) + "\n").encode("utf-8")
    )


async def async_main(rows: list[dict[str, Any]], preflight_record: dict[str, Any]) -> int:
    timeout = aiohttp.ClientTimeout(total=10800, connect=120, sock_connect=120, sock_read=900)
    connector = aiohttp.TCPConnector(limit=3, limit_per_host=3)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        selected = await asyncio.gather(
            *(run_index(session, rows[index], index) for index in MISSING)
        )
    write_final_report(list(selected), preflight_record)
    return 0 if all(item is not None for item in selected) else 2


def main() -> int:
    rows, preflight_record = preflight()
    return asyncio.run(async_main(rows, preflight_record))


if __name__ == "__main__":
    raise SystemExit(main())
