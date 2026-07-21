#!/usr/bin/env python3
"""Fail-closed BF16 Kimi reasoning-boundary diagnostic.

Live execution is impossible without an explicit ``--endpoint``.  ``--preflight``
and ``--self-test`` are offline: they verify the frozen panel/provenance and the
evidence parser respectively without opening a socket.

Stage policy:
* stage 1 uses seed 42;
* stage 2 uses seed 424242 and requires a sealed stage-1 result;
* auto runs stage 2 only when stage 1 is clean, both controls pass, and fewer
  than three of the six historical anomalies reproduce as
  ``model_omitted_transition`` or ``parser_fault``.

Every case uses exactly four sequential generation requests at concurrency 1:
the historical parsed stream (special tokens skipped), a raw parsed stream, a
raw unseparated stream, and a raw unseparated non-streaming token shadow.  There
are no generation-request retries and no automatic 32k fallback.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime as dt
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import socket
import ssl
import sys
import tempfile
import time
import traceback
from typing import Any
from typing import Iterable
import urllib.parse

import zstandard


SCHEMA = "bf16-parser-boundary-diagnostic-v2"
MODEL = "SakanaAI/Namazu-BF16"
SGLANG_COMMIT = "d01bd99bf2d8aadb1b7f8c76ed6ca534337cb6c3"
FROZEN = Path(
    "/home/ec2-user/code/namazu_quality/jfbench/data/jfbench_frozen_v3_seed42/test.jsonl.zst"
)
FROZEN_SHA256 = "fa28dca73559e5920774c51b448cb2313456e35890a43e4b243c869ce877967b"
RECOVERY_ROOT = Path(__file__).resolve().parent
HISTORICAL_RECOVERY = Path(
    "/home/ec2-user/code/namazu_quality/jfbench/data/recovery/bf16-streaming-n248-20260717T102315Z"
)
HISTORICAL_SERVE = Path(
    "/home/ec2-user/code/namazu/autoinference/deployments/namazu_bf16_8xb300_jfbench/serve.py"
)
HISTORICAL_SERVE_SHA256 = "e2b2f64e84e3ec3b020fd4d90786dbc7626320d3185b1bd4dd978b0f41f59e24"
DIAGNOSTIC_SERVE = Path(
    "/home/ec2-user/code/namazu/autoinference/deployments/namazu_bf16_8xb300_parser_diag/serve.py"
)
DIAGNOSTIC_SERVE_SHA256 = "eafbb47bfbe0a92c2f809de58649c2de1eb61cbb34e7a408b2c8b861cc550819"
MAX_TOKENS = 4096
TEMPERATURE = 0.6
TOP_P = 0.95
STAGE_SEEDS = {1: 42, 2: 424242}
MARKERS = {
    "think_start": "<think>",
    "think_end": "</think>",
    "tool_start": "<|tool_calls_section_begin|>",
}


@dataclasses.dataclass(frozen=True)
class PanelCase:
    n: int
    index: int
    physical_line: int
    role: str
    prompt_sha256: str
    frozen_line_sha256: str
    selected_sha256: str
    attempt_sha256: str
    historical_completion_tokens: int

    @property
    def key(self) -> str:
        return f"n{self.n}-index{self.index:03d}"


PANEL = (
    PanelCase(
        2,
        41,
        242,
        "anomaly",
        "fe0d90bf85aabc94a17a6f72d425609d94301743583fab7a07f6c31a7278fb78",
        "7490706429df8463e4bb21148c716cc6feba973abad77212d52e3de1b7152127",
        "ffb0741f7c9e5c734ff5e0a4f5b4d9a18a90a2b41e581747e978dbd8a5c658d3",
        "7746c9404f194ca5835342734fdd842f25b8198696eb28f0ab30595d89ec419e",
        308,
    ),
    PanelCase(
        2,
        65,
        266,
        "anomaly",
        "dd6f95e737fbaf62b6ffa38aa53dd9aa7684d960b4539b9e067329b483f46184",
        "56af41c211604a4c7e087adcab1e0c612c52285d430cb4ed6b5c4b2fab369a90",
        "6419a8981924f84abc5c36d2ba60bedb761c8e9780d555607e36206fea7dc5de",
        "d72531c2ca905342136eac8fd337214b2fcfd599198713e54a23a2bb6fe8e978",
        1750,
    ),
    PanelCase(
        4,
        54,
        455,
        "anomaly",
        "86e47f34fa8dac38ce91cb99b37e90ede02330cb5640a6e54c600a48da340bde",
        "443bacbcaf26e499b19d432145c0dba06228518af5b81f904232b40072533b34",
        "bf2ecc64e9281f8d77bb175a3dc5f60000378b2027f60b5805a8b697ca3d5fca",
        "25118c05a5aab34c09d620bb79c33711881962cc2112f21c75960ad559fdb1cd",
        1282,
    ),
    PanelCase(
        4,
        197,
        598,
        "anomaly",
        "767ee28b59f6f32a5fabe9837bebf95008ecf773fc269a7ff54182a80bba6cf7",
        "6131aa57ea28f218098c95ea1ed882a8c4a19d96d95fe8fa59f6ca3bb0922cec",
        "38b5c64f2389be6be497dfe3a6093fe9b122ffc44b527e7be007a4b370547896",
        "18edb95562410c2e5f8cfdcff5869397cbefcda8ae41e3419e165ffd13d279b3",
        98,
    ),
    PanelCase(
        8,
        134,
        735,
        "anomaly",
        "d4df38fcd846b91403776f4c684841fcae50abbe1da403c250b0386b098c63e2",
        "4ede5cebe33ba95d3edc348a1d2f5e1826d663bfe1946634cba936bdebbe59c5",
        "9a0fe38d1bed8ae9e869dec5fbc8ffe2d4d691b51fc7bc97022dd81cba6d8d10",
        "25f792449bb9d18b9abebeaf5e34ea0263205a88b9b6e754cab0fa20e3f520e7",
        1183,
    ),
    PanelCase(
        8,
        173,
        774,
        "anomaly",
        "204f4cf3a909094519f02ac55c8231b9025fda799ad42d59021342680ec8daa1",
        "d0703cb472c82253c88677d0194714a9b7533ba529ae3cda384a93789f9029a6",
        "5f6638e5b38e19a73634e901dec1f74f9a30b9a908414a815ca283c163dfa044",
        "148fa888b78f43e9992c2071417db63fb39038a9f94563ef682e25d77b3e6ead",
        355,
    ),
    PanelCase(
        2,
        120,
        321,
        "control",
        "f625932c2d21e9d81d0acd2dc729de69be0d7c760908083d4fb541ec6f1be387",
        "141bc5046ca00c0d525b52b940adac124a60823dcdcaee342ffa1a4b35a55f1c",
        "2c9800acf570a3fff106ce39ed6a769d38fea947bfd313c8a74c2f6ca9088d19",
        "2f86e6ca47ca999dd7b4b8b522919913c30f39f67c9c51a71a29ec9fe38e4d87",
        1265,
    ),
    PanelCase(
        8,
        137,
        738,
        "control",
        "f18bfa07ea3024825604ec9729740f51c1e7ea16b38f1238cc4ff56a011d8b36",
        "0f939c9235b61e01d69a8afd266d318d2c7d3f498460d4f917844f70aeb09f4d",
        "956d36441fb816bcea04a753f8bbd075ff2cc4021441901832ef721019da091c",
        "e1976536c5a967ab35020b199bf3f86db36d7be45bfd944fe17d469e9ccc66d7",
        1087,
    ),
)


class DiagnosticError(RuntimeError):
    pass


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.chmod(0o700)


def atomic_write(path: Path, data: bytes) -> None:
    ensure_dir(path.parent)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
        path.chmod(0o600)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(name)


def atomic_json(path: Path, value: Any) -> None:
    atomic_write(path, canonical_json_bytes(value))


@contextlib.contextmanager
def exclusive_live_lock() -> Iterable[None]:
    ensure_dir(RECOVERY_ROOT)
    path = RECOVERY_ROOT / "runner.lock"
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    os.fchmod(descriptor, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise DiagnosticError("another live diagnostic runner holds runner.lock") from error
        os.ftruncate(descriptor, 0)
        os.write(
            descriptor,
            canonical_json_bytes({"pid": os.getpid(), "locked_at_utc": utc_now()}),
        )
        os.fsync(descriptor)
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def read_json(path: Path) -> Any:
    with path.open("rb") as handle:
        return json.load(handle)


def decompress_frozen() -> tuple[list[bytes], list[dict[str, Any]]]:
    if sha_file(FROZEN) != FROZEN_SHA256:
        raise DiagnosticError("frozen dataset SHA256 mismatch")
    with FROZEN.open("rb") as source:
        with zstandard.ZstdDecompressor().stream_reader(source) as reader:
            raw = reader.read()
    lines = raw.splitlines(keepends=True)
    if len(lines) != 800:
        raise DiagnosticError(f"expected 800 frozen lines, found {len(lines)}")
    rows = [json.loads(line) for line in lines]
    return lines, rows


def historical_paths(case: PanelCase) -> tuple[Path, Path]:
    tier = HISTORICAL_RECOVERY / f"tier-{case.n}"
    return (
        tier / f"index-{case.index:03d}-selected.json",
        tier / f"index-{case.index:03d}-attempt-1.json",
    )


def offline_preflight() -> dict[str, Any]:
    if sha_file(HISTORICAL_SERVE) != HISTORICAL_SERVE_SHA256:
        raise DiagnosticError("historical BF16 serve changed")
    if not DIAGNOSTIC_SERVE.is_file():
        raise DiagnosticError("diagnostic serve.py is missing")
    if sha_file(DIAGNOSTIC_SERVE) != DIAGNOSTIC_SERVE_SHA256:
        raise DiagnosticError("diagnostic serve.py changed after review")
    lines, rows = decompress_frozen()
    tier_rows = {
        n: [row for row in rows if len(row.get("constraints", [])) == n] for n in (1, 2, 4, 8)
    }
    if {n: len(value) for n, value in tier_rows.items()} != {1: 200, 2: 200, 4: 200, 8: 200}:
        raise DiagnosticError("frozen tier cardinality mismatch")
    checked = []
    for case in PANEL:
        line = lines[case.physical_line - 1].rstrip(b"\r\n")
        row = json.loads(line)
        indexed = tier_rows[case.n][case.index]
        if row != indexed:
            raise DiagnosticError(f"{case.key}: physical-line/index mapping mismatch")
        if sha_bytes(line) != case.frozen_line_sha256:
            raise DiagnosticError(f"{case.key}: frozen-line hash mismatch")
        prompt = row.get("prompt")
        if not isinstance(prompt, str) or sha_bytes(prompt.encode()) != case.prompt_sha256:
            raise DiagnosticError(f"{case.key}: prompt hash mismatch")
        selected_path, attempt_path = historical_paths(case)
        if sha_file(selected_path) != case.selected_sha256:
            raise DiagnosticError(f"{case.key}: selected-file hash mismatch")
        if sha_file(attempt_path) != case.attempt_sha256:
            raise DiagnosticError(f"{case.key}: attempt-file hash mismatch")
        selected = read_json(selected_path)
        attempt = read_json(attempt_path)
        expected_empty = case.role == "anomaly"
        if bool(selected.get("response")) == expected_empty:
            raise DiagnosticError(f"{case.key}: historical empty/nonempty role mismatch")
        if selected.get("finish_reason") != "stop":
            raise DiagnosticError(f"{case.key}: historical finish was not stop")
        if selected.get("usage", {}).get("completion_tokens") != case.historical_completion_tokens:
            raise DiagnosticError(f"{case.key}: historical completion-token mismatch")
        if selected.get("attempt_file_sha256") != case.attempt_sha256:
            raise DiagnosticError(f"{case.key}: selected lineage mismatch")
        for artifact in (selected, attempt):
            if (
                artifact.get("n_constraints") != case.n
                or artifact.get("prompt_index") != case.index
            ):
                raise DiagnosticError(f"{case.key}: historical identity mismatch")
            if artifact.get("prompt_sha256") != case.prompt_sha256:
                raise DiagnosticError(f"{case.key}: historical prompt mismatch")
        checked.append(
            {
                "key": case.key,
                "role": case.role,
                "physical_line_1_based": case.physical_line,
                "prompt_sha256": case.prompt_sha256,
                "frozen_line_sha256_without_newline": case.frozen_line_sha256,
                "selected_sha256": case.selected_sha256,
                "attempt_sha256": case.attempt_sha256,
                "data_id": row.get("data_id"),
                "constraints_sha256": sha_bytes(canonical_json_bytes(row.get("constraints"))),
                "frozen_row": row,
            }
        )
    return {
        "schema": SCHEMA,
        "checked_at_utc": utc_now(),
        "frozen_path": str(FROZEN),
        "frozen_sha256": FROZEN_SHA256,
        "historical_serve_sha256": HISTORICAL_SERVE_SHA256,
        "diagnostic_serve_sha256": DIAGNOSTIC_SERVE_SHA256,
        "runner_sha256": sha_file(Path(__file__).resolve()),
        "pinned_chat_schema_proof": {
            "sglang_commit": SGLANG_COMMIT,
            "protocol_source": "python/sglang/srt/entrypoints/openai/protocol.py",
            "serving_source": "python/sglang/srt/entrypoints/openai/serving_chat.py",
            "request_fields": [
                "messages",
                "input_ids",
                "return_prompt_token_ids",
                "return_meta_info",
            ],
            "contract": (
                "messages are required; input_ids bypass chat-template tokenization while "
                "messages remain available for stop/tool metadata; prompt IDs/meta info are "
                "non-streaming-only response extensions"
            ),
        },
        "four_arm_request_diff_contract": [
            {
                "arm": "historical-parsed-stream",
                "stream": True,
                "separate_reasoning": True,
                "skip_special_tokens": True,
            },
            {
                "arm": "raw-parsed-stream",
                "stream": True,
                "separate_reasoning": True,
                "skip_special_tokens": False,
            },
            {
                "arm": "raw-unseparated-stream",
                "stream": True,
                "separate_reasoning": False,
                "skip_special_tokens": False,
            },
            {
                "arm": "token-shadow",
                "stream": False,
                "separate_reasoning": False,
                "skip_special_tokens": False,
                "return_prompt_token_ids": True,
                "return_meta_info": True,
            },
        ],
        "expected_serving_provenance": {
            "environment": "cust-sakana",
            "volume": "kimi-k2.6",
            "checkpoint_path": "/bf16/Namazu_Kimi_BF16",
            "model": MODEL,
            "gpu": "B300:8",
            "tensor_parallel": 8,
            "dtype": "bfloat16",
            "kv_cache_dtype": "fp8_e4m3",
            "attention_backend": "tokenspeed_mla",
            "moe_runner_backend": "triton",
            "speculative_decoding": False,
            "target_concurrency": 1,
            "sglang_image": "lmsysorg/sglang:v0.5.14-cu130",
            "sglang_commit": SGLANG_COMMIT,
            "startup_timeout_seconds": 5400,
            "min_containers": 1,
            "max_containers": 1,
            "source_volume_mutable_without_full_weight_manifest": True,
        },
        "panel": checked,
    }


class EndpointClient:
    def __init__(self, endpoint: str, timeout: float):
        parsed = urllib.parse.urlsplit(endpoint)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise DiagnosticError("--endpoint must be an http(s) origin")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise DiagnosticError("endpoint credentials, query, and fragment are forbidden")
        if parsed.path not in {"", "/"}:
            raise DiagnosticError("--endpoint must not include an API path")
        self.scheme = parsed.scheme
        self.host = parsed.hostname or ""
        self.port = parsed.port
        self.origin = f"{parsed.scheme}://{parsed.netloc}".rstrip("/")
        self.timeout = timeout

    def _connection(self) -> http.client.HTTPConnection:
        if self.scheme == "https":
            return http.client.HTTPSConnection(
                self.host,
                self.port,
                timeout=self.timeout,
                context=ssl.create_default_context(),
            )
        return http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)

    @staticmethod
    def _safe_headers(response: http.client.HTTPResponse) -> dict[str, str]:
        allowed = {"content-type", "date", "server", "x-request-id", "x-modal-request-id"}
        return {
            key.lower(): value for key, value in response.getheaders() if key.lower() in allowed
        }

    def request_json(
        self,
        method: str,
        path: str,
        payload: Any | None = None,
        raw_path: Path | None = None,
    ) -> dict[str, Any]:
        body = None if payload is None else canonical_json_bytes(payload)
        headers = {"Accept": "application/json"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        connection = self._connection()
        try:
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            raw = response.read()
            if raw_path is not None:
                atomic_write(raw_path, raw)
            result = {
                "status": response.status,
                "headers": self._safe_headers(response),
                "raw_sha256": sha_bytes(raw),
                "raw_length": len(raw),
                "json": None,
            }
            if raw_path is not None:
                result["raw_path"] = raw_path.name
            try:
                result["json"] = json.loads(raw)
            except Exception as error:
                result["json_error"] = f"{type(error).__name__}: {error}"
            return result
        finally:
            connection.close()

    def stream_to_file(self, path: str, payload: dict[str, Any], raw_path: Path) -> dict[str, Any]:
        body = canonical_json_bytes(payload)
        connection = self._connection()
        ensure_dir(raw_path.parent)
        partial = raw_path.with_suffix(raw_path.suffix + ".partial")
        chunks: list[dict[str, Any]] = []
        started = time.monotonic()
        response: http.client.HTTPResponse | None = None
        try:
            connection.request(
                "POST",
                path,
                body=body,
                headers={"Accept": "text/event-stream", "Content-Type": "application/json"},
            )
            response = connection.getresponse()
            offset = 0
            with partial.open("wb") as output:
                os.fchmod(output.fileno(), 0o600)
                while True:
                    chunk = response.read1(64 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
                    output.flush()
                    os.fsync(output.fileno())
                    chunks.append(
                        {
                            "offset_start": offset,
                            "offset_end": offset + len(chunk),
                            "monotonic_seconds": time.monotonic() - started,
                            "received_at_utc": utc_now(),
                            "sha256": sha_bytes(chunk),
                        }
                    )
                    offset += len(chunk)
            os.replace(partial, raw_path)
            raw_path.chmod(0o600)
            raw = raw_path.read_bytes()
            return {
                "status": response.status,
                "headers": self._safe_headers(response),
                "raw_sha256": sha_bytes(raw),
                "raw_length": len(raw),
                "elapsed_seconds": time.monotonic() - started,
                "read_chunks": chunks,
            }
        except Exception as error:
            atomic_json(
                raw_path.with_suffix(raw_path.suffix + ".transport.partial.json"),
                {
                    "status": response.status if response is not None else None,
                    "headers": self._safe_headers(response) if response is not None else {},
                    "read_chunks": chunks,
                    "partial_path": partial.name if partial.exists() else None,
                    "partial_sha256": sha_file(partial) if partial.exists() else None,
                    "partial_length": partial.stat().st_size if partial.exists() else 0,
                    "failed_at_utc": utc_now(),
                    "error": f"{type(error).__name__}: {error}",
                },
            )
            raise
        finally:
            connection.close()


_EVENT_END = re.compile(rb"\r?\n\r?\n")


def parse_sse(raw: bytes, read_chunks: list[dict[str, Any]]) -> dict[str, Any]:
    events = []
    cursor = 0
    done = False
    while cursor < len(raw):
        match = _EVENT_END.search(raw, cursor)
        if match is None:
            if raw[cursor:].strip():
                raise DiagnosticError("trailing incomplete SSE event")
            break
        block = raw[cursor : match.start()]
        event_end = match.end()
        data_lines = []
        comments = []
        for line in block.splitlines():
            if line.startswith(b"data:"):
                data_lines.append(line[5:].lstrip(b" "))
            elif line.startswith(b":"):
                comments.append(line[1:].lstrip(b" ").decode("utf-8", "replace"))
        if not data_lines:
            if comments:
                events.append(
                    {
                        "offset_start": cursor,
                        "offset_end": event_end,
                        "comments": comments,
                    }
                )
                cursor = event_end
                continue
            raise DiagnosticError("SSE event had no data field")
        data = b"\n".join(data_lines)
        received = next(
            (
                chunk["received_at_utc"]
                for chunk in read_chunks
                if event_end <= chunk["offset_end"]
            ),
            None,
        )
        event: dict[str, Any] = {
            "offset_start": cursor,
            "offset_end": event_end,
            "data_sha256": sha_bytes(data),
            "received_at_utc": received,
        }
        if data == b"[DONE]":
            if done:
                raise DiagnosticError("duplicate [DONE]")
            done = True
            event["done"] = True
        else:
            if done:
                raise DiagnosticError("SSE data followed [DONE]")
            try:
                event["json"] = json.loads(data)
            except Exception as error:
                raise DiagnosticError(f"invalid SSE JSON: {error}") from error
        events.append(event)
        cursor = event_end
    if not done or not events or not events[-1].get("done"):
        raise DiagnosticError("SSE stream did not end with [DONE]")
    return {"events": events, "done_received": done}


def summarize_chat_stream(parsed: dict[str, Any]) -> dict[str, Any]:
    content: list[str] = []
    reasoning: list[str] = []
    finish_reasons: list[str] = []
    usage = None
    response_ids = set()
    model_ids = set()
    logprob_tokens: list[str] = []
    logprob_values: list[float] = []
    json_events = 0
    for event in parsed["events"]:
        obj = event.get("json")
        if obj is None:
            continue
        json_events += 1
        if obj.get("id"):
            response_ids.add(obj["id"])
        if obj.get("model"):
            model_ids.add(obj["model"])
        if obj.get("usage") is not None:
            usage = obj["usage"]
        for choice in obj.get("choices", []):
            delta = choice.get("delta") or {}
            if delta.get("content") is not None:
                content.append(delta["content"])
            if delta.get("reasoning_content") is not None:
                reasoning.append(delta["reasoning_content"])
            if choice.get("finish_reason") is not None:
                finish_reasons.append(choice["finish_reason"])
            for token in (choice.get("logprobs") or {}).get("content") or []:
                if not isinstance(token.get("token"), str) or not isinstance(
                    token.get("logprob"), (int, float)
                ):
                    raise DiagnosticError("stream logprob token schema mismatch")
                logprob_tokens.append(token["token"])
                logprob_values.append(float(token["logprob"]))
    if len(finish_reasons) != 1:
        raise DiagnosticError(f"expected one finish reason, got {finish_reasons}")
    if usage is None:
        raise DiagnosticError("stream omitted final usage")
    if model_ids != {MODEL}:
        raise DiagnosticError(f"unexpected streamed model identity: {model_ids}")
    return {
        "content": "".join(content),
        "reasoning_content": "".join(reasoning),
        "finish_reason": finish_reasons[0],
        "usage": usage,
        "response_ids": sorted(response_ids),
        "json_event_count": json_events,
        "output_token_text": logprob_tokens,
        "output_token_logprobs": logprob_values,
        "done_received": parsed["done_received"],
    }


def marker_positions(ids: list[int], needle: list[int]) -> list[int]:
    if not needle:
        raise DiagnosticError("marker tokenization produced no IDs")
    return [
        index
        for index in range(len(ids) - len(needle) + 1)
        if ids[index : index + len(needle)] == needle
    ]


def independent_kimi_split(raw_text: str) -> dict[str, Any]:
    processed = raw_text
    stripped_start = False
    while processed.startswith(MARKERS["think_start"]):
        processed = processed[len(MARKERS["think_start"]) :]
        stripped_start = True
    candidates = []
    for name in ("think_end", "tool_start"):
        position = processed.find(MARKERS[name])
        if position >= 0:
            candidates.append((position, name))
    if not candidates:
        return {
            "reasoning_text": processed,
            "text": "",
            "transition": None,
            "transition_position_after_start_strip": None,
            "stripped_think_start": stripped_start,
        }
    position, name = min(candidates)
    suffix_start = position + len(MARKERS[name]) if name == "think_end" else position
    return {
        "reasoning_text": processed[:position],
        # The pinned parser preserves the tool-section marker in normal text.
        "text": processed[suffix_start:],
        "transition": name,
        "transition_position_after_start_strip": position,
        "stripped_think_start": stripped_start,
    }


def extract_shadow(response: dict[str, Any]) -> dict[str, Any]:
    if response.get("status") != 200 or not isinstance(response.get("json"), dict):
        raise DiagnosticError("token shadow was not HTTP 200 JSON")
    obj = response["json"]
    if obj.get("model") != MODEL or len(obj.get("choices", [])) != 1:
        raise DiagnosticError("token shadow identity/cardinality mismatch")
    choice = obj["choices"][0]
    message = choice.get("message") or {}
    meta = choice.get("meta_info")
    if not isinstance(meta, dict):
        raise DiagnosticError("token shadow omitted choice.meta_info")
    triples = meta.get("output_token_logprobs")
    if not isinstance(triples, list):
        raise DiagnosticError("token shadow omitted output_token_logprobs")
    ids: list[int] = []
    texts: list[str] = []
    values: list[float] = []
    for index, triple in enumerate(triples):
        if not isinstance(triple, list) or len(triple) < 3:
            raise DiagnosticError(f"token shadow tuple {index} lacks [logprob,id,text]")
        value, token_id, token_text = triple[:3]
        if (
            not isinstance(value, (int, float))
            or not isinstance(token_id, int)
            or not isinstance(token_text, str)
        ):
            raise DiagnosticError(f"token shadow tuple {index} has invalid types")
        values.append(float(value))
        ids.append(token_id)
        texts.append(token_text)
    content = message.get("content") or ""
    if "".join(texts) != content:
        raise DiagnosticError("meta tuple token text does not exactly reconstruct shadow content")
    openai_tokens = ((choice.get("logprobs") or {}).get("content")) or []
    if [item.get("token") for item in openai_tokens] != texts:
        raise DiagnosticError("OpenAI logprob tokens disagree with meta tuple text")
    prompt_ids = choice.get("prompt_token_ids")
    if not isinstance(prompt_ids, list) or not all(isinstance(value, int) for value in prompt_ids):
        raise DiagnosticError("token shadow omitted exact prompt_token_ids")
    return {
        "content": content,
        "reasoning_content": message.get("reasoning_content"),
        "finish_reason": choice.get("finish_reason"),
        "usage": obj.get("usage"),
        "prompt_token_ids": prompt_ids,
        "output_token_ids": ids,
        "output_token_text": texts,
        "output_token_logprobs": values,
        "meta_info": meta,
    }


def classify_case(
    *,
    role: str,
    historical_parsed: dict[str, Any],
    raw_parsed: dict[str, Any],
    unseparated: dict[str, Any],
    shadow: dict[str, Any],
    detok_false: str,
    replay: dict[str, Any],
    marker_ids: dict[str, list[int]],
) -> dict[str, Any]:
    errors = []
    if historical_parsed.get("output_token_text") != shadow["output_token_text"]:
        errors.append("historical parsed stream/shadow ordered token-text mismatch")
    if raw_parsed.get("output_token_text") != shadow["output_token_text"]:
        errors.append("raw parsed stream/shadow ordered token-text mismatch")
    if unseparated["reasoning_content"]:
        errors.append("unseparated stream unexpectedly returned reasoning_content")
    if shadow["reasoning_content"]:
        errors.append("unseparated shadow unexpectedly returned reasoning_content")
    if unseparated["content"] != shadow["content"]:
        errors.append("unseparated stream/shadow token text mismatch")
    if unseparated["output_token_text"] != shadow["output_token_text"]:
        errors.append("unseparated stream/shadow ordered logprob token sequence mismatch")
    for name, arm in (
        ("historical parsed stream", historical_parsed),
        ("raw parsed stream", raw_parsed),
        ("raw unseparated stream", unseparated),
    ):
        if arm.get("output_token_logprobs") != shadow["output_token_logprobs"]:
            errors.append(f"{name}/shadow ordered token-logprob mismatch")
    if detok_false != shadow["content"]:
        errors.append("detokenize(skip_special=false) disagrees with token text")
    finish_reasons = {
        "historical_parsed": historical_parsed.get("finish_reason"),
        "raw_parsed": raw_parsed.get("finish_reason"),
        "raw_unseparated": unseparated.get("finish_reason"),
        "token_shadow": shadow.get("finish_reason"),
    }
    if len(set(finish_reasons.values())) != 1:
        errors.append(f"generation arms disagree on finish reason: {finish_reasons}")
    completion_counts = [
        historical_parsed.get("usage", {}).get("completion_tokens"),
        raw_parsed.get("usage", {}).get("completion_tokens"),
        unseparated.get("usage", {}).get("completion_tokens"),
        shadow.get("usage", {}).get("completion_tokens"),
        len(shadow["output_token_ids"]),
    ]
    if (
        any(not isinstance(value, int) for value in completion_counts)
        or len(set(completion_counts)) != 1
    ):
        errors.append(f"generation arms disagree on completion-token count: {completion_counts}")
    if not isinstance(replay.get("reasoning_text"), str) or not isinstance(
        replay.get("text"), str
    ):
        errors.append("/separate_reasoning response schema mismatch")
    ids = shadow["output_token_ids"]
    positions = {name: marker_positions(ids, marker) for name, marker in marker_ids.items()}
    text_positions = {
        name: [match.start() for match in re.finditer(re.escape(MARKERS[name]), shadow["content"])]
        for name in MARKERS
    }
    for name in MARKERS:
        if bool(positions[name]) != bool(text_positions[name]):
            errors.append(f"delimiter ID/text presence mismatch for {name}")
    emitted_transition = bool(positions["think_end"] or positions["tool_start"])
    independent = independent_kimi_split(shadow["content"])
    historical_matches_independent = (
        historical_parsed["content"] == independent["text"]
        and historical_parsed["reasoning_content"] == independent["reasoning_text"]
    )
    raw_parsed_matches_independent = (
        raw_parsed["content"] == independent["text"]
        and raw_parsed["reasoning_content"] == independent["reasoning_text"]
    )
    replay_matches_independent = (
        replay.get("text") == independent["text"]
        and replay.get("reasoning_text") == independent["reasoning_text"]
    )
    if errors:
        classification = "invalid"
        escalation = "fix evidence identity mismatch before any causal attribution"
    elif next(iter(finish_reasons.values())) != "stop":
        classification = "inconclusive_finish_reason"
        escalation = (
            "do not attribute causality; rerun this case only in a separately approved "
            "32,000-token escalation with the same four-arm matrix"
        )
    elif (
        not emitted_transition
        and not historical_parsed["content"]
        and not raw_parsed["content"]
        and not independent["text"]
        and historical_matches_independent
        and raw_parsed_matches_independent
        and replay_matches_independent
    ):
        classification = "model_omitted_transition"
        escalation = None
    elif (
        emitted_transition
        and not independent["text"]
        and historical_matches_independent
        and raw_parsed_matches_independent
        and replay_matches_independent
    ):
        classification = "model_omitted_answer_suffix"
        escalation = None
    elif (
        emitted_transition
        and bool(independent["text"])
        and raw_parsed_matches_independent
        and replay_matches_independent
        and not historical_matches_independent
    ):
        classification = "historical_skip_special_tokens_loss"
        escalation = None
    elif (
        emitted_transition
        and bool(independent["text"])
        and (not raw_parsed_matches_independent or not replay_matches_independent)
    ):
        classification = "parser_fault"
        escalation = None
    elif (
        historical_matches_independent
        and raw_parsed_matches_independent
        and replay_matches_independent
    ):
        classification = "healthy"
        escalation = None
    else:
        classification = "invalid"
        escalation = "inspect raw SSE and token shadow before adding a new causal class"
        errors.append(
            "four-arm parser evidence disagrees without a classifiable boundary mechanism"
        )
    control_gate = role != "control" or (
        classification == "healthy"
        and emitted_transition
        and bool(historical_parsed["content"])
        and bool(raw_parsed["content"])
        and historical_parsed["finish_reason"] == "stop"
        and raw_parsed["finish_reason"] == "stop"
        and shadow["finish_reason"] == "stop"
    )
    mechanism_reproduced = (
        role == "anomaly"
        and classification
        in {
            "model_omitted_transition",
            "model_omitted_answer_suffix",
            "historical_skip_special_tokens_loss",
            "parser_fault",
        }
        and not historical_parsed["content"]
        and historical_parsed["finish_reason"] == "stop"
        and raw_parsed["finish_reason"] == "stop"
        and shadow["finish_reason"] == "stop"
    )
    return {
        "classification": classification,
        "hard_errors": errors,
        "emitted_transition": emitted_transition,
        "delimiter_token_positions": positions,
        "delimiter_text_positions": text_positions,
        "independent_raw_split": independent,
        "historical_parsed_matches_independent_split": historical_matches_independent,
        "raw_parsed_matches_independent_split": raw_parsed_matches_independent,
        "replay_matches_independent_split": replay_matches_independent,
        "finish_reasons": finish_reasons,
        "evidence_clean": classification
        in {
            "healthy",
            "model_omitted_transition",
            "model_omitted_answer_suffix",
            "historical_skip_special_tokens_loss",
            "parser_fault",
        },
        "escalation_recommendation": escalation,
        "control_gate": control_gate,
        "historical_stop_empty_mechanism_reproduced": mechanism_reproduced,
    }


def chat_payload(
    prompt: str,
    prompt_ids: list[int],
    seed: int,
    *,
    stream: bool,
    separated: bool,
    skip_special_tokens: bool,
    shadow: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "input_ids": prompt_ids,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_tokens": MAX_TOKENS,
        "seed": seed,
        "n": 1,
        "frequency_penalty": 0,
        "presence_penalty": 0,
        "tool_choice": "none",
        "chat_template_kwargs": {"thinking": True},
        "separate_reasoning": separated,
        "stream_reasoning": True,
        "skip_special_tokens": skip_special_tokens,
        "logprobs": True,
        "top_logprobs": 0,
        "stream": stream,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    if shadow:
        payload.update(
            {
                "return_meta_info": True,
                "return_prompt_token_ids": True,
            }
        )
    return payload


def validate_request_matrix(
    historical_parsed: dict[str, Any],
    raw_parsed: dict[str, Any],
    unseparated: dict[str, Any],
    shadow: dict[str, Any],
) -> None:
    def without(payload: dict[str, Any], names: set[str]) -> dict[str, Any]:
        return {key: value for key, value in payload.items() if key not in names}

    if without(historical_parsed, {"skip_special_tokens"}) != without(
        raw_parsed, {"skip_special_tokens"}
    ):
        raise DiagnosticError("historical/raw parsed request matrix has undeclared drift")
    if without(raw_parsed, {"separate_reasoning"}) != without(
        unseparated, {"separate_reasoning"}
    ):
        raise DiagnosticError("raw parsed/unseparated request matrix has undeclared drift")
    shadow_only = {
        "stream",
        "stream_options",
        "return_meta_info",
        "return_prompt_token_ids",
    }
    if without(unseparated, shadow_only) != without(shadow, shadow_only):
        raise DiagnosticError("stream/shadow request matrix has undeclared drift")


def checked_json(
    client: EndpointClient, path: str, payload: dict[str, Any], label: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    response = client.request_json("POST", path, payload)
    if response["status"] != 200 or not isinstance(response.get("json"), dict):
        raise DiagnosticError(
            f"{label} failed: HTTP {response['status']} {response.get('json_error', '')}"
        )
    return response["json"], response


def run_stream_arm(
    client: EndpointClient, case_dir: Path, name: str, payload: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    request_record = {
        "schema": SCHEMA,
        "arm": name,
        "started_at_utc": utc_now(),
        "request_sha256": sha_bytes(canonical_json_bytes(payload)),
        "request": payload,
        "status": "started",
    }
    record_path = case_dir / f"{name}.json"
    atomic_json(record_path, request_record)
    raw_path = case_dir / f"{name}.sse"
    try:
        transport = client.stream_to_file("/v1/chat/completions", payload, raw_path)
        if transport["status"] != 200:
            raise DiagnosticError(f"{name}: HTTP {transport['status']}")
        if (
            not transport["headers"]
            .get("content-type", "")
            .lower()
            .startswith("text/event-stream")
        ):
            raise DiagnosticError(f"{name}: response was not text/event-stream")
        parsed_events = parse_sse(raw_path.read_bytes(), transport["read_chunks"])
        summary = summarize_chat_stream(parsed_events)
        event_path = case_dir / f"{name}-events.json"
        atomic_json(event_path, {"transport": transport, "parsed_sse": parsed_events})
        request_record.update(
            {
                "status": "complete",
                "completed_at_utc": utc_now(),
                "transport": transport,
                "summary": summary,
                "events_path": event_path.name,
            }
        )
        atomic_json(record_path, request_record)
        return summary, request_record
    except Exception as error:
        request_record.update(
            {
                "status": "failed",
                "completed_at_utc": utc_now(),
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            }
        )
        atomic_json(record_path, request_record)
        raise


def run_case(
    client: EndpointClient,
    stage_dir: Path,
    case: PanelCase,
    prompt: str,
    seed: int,
    marker_ids: dict[str, list[int]],
) -> dict[str, Any]:
    case_dir = stage_dir / "cases" / case.key
    ensure_dir(case_dir)
    base = {
        "schema": SCHEMA,
        "case": dataclasses.asdict(case),
        "started_at_utc": utc_now(),
        "seed": seed,
        "max_tokens": MAX_TOKENS,
        "status": "started",
    }
    atomic_json(case_dir / "CASE.json", base)
    try:
        tokenize_payload = {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "tool_choice": "none",
            "chat_template_kwargs": {"thinking": True},
        }
        tokenized, tokenize_transport = checked_json(
            client, "/v1/tokenize", tokenize_payload, f"{case.key} tokenize"
        )
        prompt_ids = tokenized.get("tokens")
        if (
            not isinstance(prompt_ids, list)
            or not prompt_ids
            or not all(isinstance(value, int) for value in prompt_ids)
        ):
            raise DiagnosticError(f"{case.key}: tokenize did not return a nonempty integer list")
        atomic_json(
            case_dir / "tokenize.json",
            {
                "request": tokenize_payload,
                "request_sha256": sha_bytes(canonical_json_bytes(tokenize_payload)),
                "response": tokenized,
                "transport": tokenize_transport,
            },
        )
        historical_parsed_payload = chat_payload(
            prompt,
            prompt_ids,
            seed,
            stream=True,
            separated=True,
            skip_special_tokens=True,
            shadow=False,
        )
        raw_parsed_payload = chat_payload(
            prompt,
            prompt_ids,
            seed,
            stream=True,
            separated=True,
            skip_special_tokens=False,
            shadow=False,
        )
        raw_unseparated_payload = chat_payload(
            prompt,
            prompt_ids,
            seed,
            stream=True,
            separated=False,
            skip_special_tokens=False,
            shadow=False,
        )
        shadow_payload = chat_payload(
            prompt,
            prompt_ids,
            seed,
            stream=False,
            separated=False,
            skip_special_tokens=False,
            shadow=True,
        )
        validate_request_matrix(
            historical_parsed_payload,
            raw_parsed_payload,
            raw_unseparated_payload,
            shadow_payload,
        )

        historical_parsed, _ = run_stream_arm(
            client,
            case_dir,
            "historical-parsed-stream",
            historical_parsed_payload,
        )
        raw_parsed, _ = run_stream_arm(
            client, case_dir, "raw-parsed-stream", raw_parsed_payload
        )
        unseparated, _ = run_stream_arm(
            client, case_dir, "raw-unseparated-stream", raw_unseparated_payload
        )
        shadow_started = {
            "schema": SCHEMA,
            "arm": "token-shadow",
            "started_at_utc": utc_now(),
            "request": shadow_payload,
            "request_sha256": sha_bytes(canonical_json_bytes(shadow_payload)),
            "status": "started",
        }
        atomic_json(case_dir / "token-shadow.json", shadow_started)
        shadow_transport = client.request_json(
            "POST",
            "/v1/chat/completions",
            shadow_payload,
            raw_path=case_dir / "token-shadow.body",
        )
        shadow = extract_shadow(shadow_transport)
        if shadow["prompt_token_ids"] != prompt_ids:
            raise DiagnosticError(f"{case.key}: injected prompt IDs were not preserved exactly")
        shadow_started.update(
            {
                "status": "complete",
                "completed_at_utc": utc_now(),
                "transport": shadow_transport,
                "shadow": shadow,
            }
        )
        atomic_json(case_dir / "token-shadow.json", shadow_started)

        detokenized = {}
        for skip in (False, True):
            payload = {
                "model": MODEL,
                "tokens": shadow["output_token_ids"],
                "skip_special_tokens": skip,
            }
            obj, transport = checked_json(
                client, "/v1/detokenize", payload, f"{case.key} detokenize {skip}"
            )
            if not isinstance(obj.get("text"), str):
                raise DiagnosticError(f"{case.key}: detokenize response lacked text")
            detokenized[str(skip).lower()] = {
                "request": payload,
                "response": obj,
                "transport": transport,
            }
        atomic_json(case_dir / "detokenize.json", detokenized)

        replay_text = detokenized["false"]["response"]["text"]
        replay_prefixed = not replay_text.startswith(MARKERS["think_start"])
        if replay_prefixed:
            replay_text = MARKERS["think_start"] + replay_text
        replay_payload = {"text": replay_text, "reasoning_parser": "kimi_k2"}
        replay, replay_transport = checked_json(
            client, "/separate_reasoning", replay_payload, f"{case.key} replay"
        )
        atomic_json(
            case_dir / "separate-reasoning-replay.json",
            {
                "request": replay_payload,
                "prefix_think_inserted": replay_prefixed,
                "response": replay,
                "transport": replay_transport,
            },
        )
        analysis = classify_case(
            role=case.role,
            historical_parsed=historical_parsed,
            raw_parsed=raw_parsed,
            unseparated=unseparated,
            shadow=shadow,
            detok_false=detokenized["false"]["response"]["text"],
            replay=replay,
            marker_ids=marker_ids,
        )
        base.update(
            {
                "status": "complete" if analysis["classification"] != "invalid" else "invalid",
                "completed_at_utc": utc_now(),
                "prompt_token_count": len(prompt_ids),
                "output_token_count": len(shadow["output_token_ids"]),
                "historical_parsed": historical_parsed,
                "raw_parsed": raw_parsed,
                "unseparated_content_sha256": sha_bytes(unseparated["content"].encode()),
                "shadow_content_sha256": sha_bytes(shadow["content"].encode()),
                "analysis": analysis,
            }
        )
        atomic_json(case_dir / "CASE.json", base)
        if analysis["classification"] == "invalid":
            raise DiagnosticError(f"{case.key}: invalid evidence: {analysis['hard_errors']}")
        return base
    except Exception as error:
        if base.get("status") != "invalid":
            base.update(
                {
                    "status": "failed",
                    "completed_at_utc": utc_now(),
                    "error": f"{type(error).__name__}: {error}",
                    "traceback": traceback.format_exc(),
                }
            )
            atomic_json(case_dir / "CASE.json", base)
        raise


def wait_ready(client: EndpointClient, timeout: float, interval: float) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    attempts = []
    while True:
        try:
            response = client.request_json("GET", "/v1/models")
            ids = [item.get("id") for item in (response.get("json") or {}).get("data", [])]
            attempt = {
                "at_utc": utc_now(),
                "status": response["status"],
                "model_ids": ids,
                "response_sha256": response["raw_sha256"],
            }
            attempts.append(attempt)
            if response["status"] == 200 and ids == [MODEL]:
                return {"ready": True, "attempts": attempts, "exact_model": MODEL}
        except Exception as error:
            attempts.append({"at_utc": utc_now(), "error": f"{type(error).__name__}: {error}"})
        if time.monotonic() >= deadline:
            raise DiagnosticError(f"readiness timed out after {len(attempts)} attempts")
        time.sleep(interval)


def probe_markers(client: EndpointClient) -> tuple[dict[str, list[int]], dict[str, Any]]:
    ids_by_name = {}
    evidence = {}
    for name, marker in MARKERS.items():
        payload = {"model": MODEL, "prompt": marker, "add_special_tokens": False}
        obj, transport = checked_json(client, "/v1/tokenize", payload, f"marker {name}")
        ids = obj.get("tokens")
        if (
            not isinstance(ids, list)
            or not ids
            or not all(isinstance(value, int) for value in ids)
        ):
            raise DiagnosticError(f"marker {name} did not produce token IDs")
        detokenizations = {}
        for skip in (False, True):
            detok_payload = {
                "model": MODEL,
                "tokens": ids,
                "skip_special_tokens": skip,
            }
            detok, detok_transport = checked_json(
                client,
                "/v1/detokenize",
                detok_payload,
                f"marker {name} detokenize skip={skip}",
            )
            detokenizations[str(skip).lower()] = {
                "request": detok_payload,
                "response": detok,
                "transport": detok_transport,
            }
        if detokenizations["false"]["response"].get("text") != marker:
            raise DiagnosticError(f"marker {name} failed exact round trip")
        ids_by_name[name] = ids
        evidence[name] = {
            "text": marker,
            "token_ids": ids,
            "tokenize_transport": transport,
            "detokenizations": detokenizations,
        }
    return ids_by_name, evidence


def stage_path(stage: int) -> Path:
    return RECOVERY_ROOT / f"stage-{stage}"


def seal_stage(stage_dir: Path, summary: dict[str, Any]) -> None:
    partials = list(stage_dir.rglob("*.partial"))
    if partials:
        raise DiagnosticError(f"cannot seal stage with partial files: {partials}")
    atomic_json(stage_dir / "SUMMARY.json", summary)
    entries = []
    for path in sorted(stage_dir.rglob("*")):
        if path.is_file() and path.name not in {"SHA256SUMS", "_COMPLETE"}:
            entries.append((path.relative_to(stage_dir).as_posix(), sha_file(path)))
    manifest = "".join(f"{digest}  {name}\n" for name, digest in entries).encode()
    atomic_write(stage_dir / "SHA256SUMS", manifest)
    for name, digest in entries:
        if sha_file(stage_dir / name) != digest:
            raise DiagnosticError(f"manifest self-check failed for {name}")
    complete = {
        "schema": SCHEMA,
        "status": "complete",
        "sealed_at_utc": utc_now(),
        "summary_sha256": sha_file(stage_dir / "SUMMARY.json"),
        "manifest_sha256": sha_file(stage_dir / "SHA256SUMS"),
        "file_count": len(entries),
    }
    atomic_json(stage_dir / "_COMPLETE", complete)


def analyze_stage(stage: int) -> dict[str, Any]:
    directory = stage_path(stage)
    if not (directory / "_COMPLETE").is_file():
        raise DiagnosticError(f"stage {stage} is not sealed")
    complete = read_json(directory / "_COMPLETE")
    summary = read_json(directory / "SUMMARY.json")
    manifest_path = directory / "SHA256SUMS"
    if complete.get("schema") != SCHEMA or complete.get("status") != "complete":
        raise DiagnosticError(f"stage {stage} completion seal schema/status mismatch")
    if complete.get("summary_sha256") != sha_file(directory / "SUMMARY.json"):
        raise DiagnosticError(f"stage {stage} completion seal summary hash mismatch")
    if complete.get("manifest_sha256") != sha_file(manifest_path):
        raise DiagnosticError(f"stage {stage} completion seal manifest hash mismatch")
    manifest_lines = manifest_path.read_text().splitlines()
    entries: dict[str, str] = {}
    for line in manifest_lines:
        if not re.fullmatch(r"[0-9a-f]{64}  .+", line):
            raise DiagnosticError(f"stage {stage} malformed manifest line")
        digest, name = line.split("  ", 1)
        candidate = Path(name)
        if candidate.is_absolute() or ".." in candidate.parts or name in entries:
            raise DiagnosticError(f"stage {stage} unsafe/duplicate manifest path: {name}")
        entries[name] = digest
        if sha_file(directory / name) != digest:
            raise DiagnosticError(f"stage {stage} manifest mismatch: {name}")
    if complete.get("file_count") != len(entries):
        raise DiagnosticError(f"stage {stage} completion seal file-count mismatch")
    actual_files = {
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*")
        if path.is_file() and path.name not in {"SHA256SUMS", "_COMPLETE"}
    }
    if set(entries) != actual_files:
        missing = sorted(actual_files - set(entries))
        extra = sorted(set(entries) - actual_files)
        raise DiagnosticError(
            f"stage {stage} manifest file-set mismatch: unmanifested={missing}, missing={extra}"
        )
    if summary.get("schema") != SCHEMA or summary.get("stage") != stage:
        raise DiagnosticError(f"stage {stage} summary schema/stage mismatch")
    return summary


def run_stage(
    client: EndpointClient, stage: int, preflight: dict[str, Any], ready: dict[str, Any]
) -> dict[str, Any]:
    directory = stage_path(stage)
    if directory.exists() and any(directory.iterdir()):
        raise DiagnosticError(f"refusing to overwrite nonempty {directory}")
    ensure_dir(directory)
    atomic_json(directory / "PREFLIGHT.json", preflight)
    atomic_json(directory / "READINESS.json", ready)
    marker_ids, marker_evidence = probe_markers(client)
    atomic_json(directory / "MARKER_PROBES.json", marker_evidence)
    _, rows = decompress_frozen()
    tiers = {n: [row for row in rows if len(row.get("constraints", [])) == n] for n in (2, 4, 8)}
    cases = []
    try:
        for case in PANEL:
            prompt = tiers[case.n][case.index]["prompt"]
            cases.append(run_case(client, directory, case, prompt, STAGE_SEEDS[stage], marker_ids))
        classifications = {
            item["case"]["key"]
            if "key" in item["case"]
            else f"n{item['case']['n']}-index{item['case']['index']:03d}": item["analysis"][
                "classification"
            ]
            for item in cases
        }
        anomaly_reproductions = sum(
            item["analysis"]["historical_stop_empty_mechanism_reproduced"] for item in cases
        )
        controls_pass = all(
            item["analysis"]["control_gate"] for item in cases if item["case"]["role"] == "control"
        )
        escalation_required = [
            {
                "key": f"n{item['case']['n']}-index{item['case']['index']:03d}",
                "classification": item["analysis"]["classification"],
                "recommendation": item["analysis"]["escalation_recommendation"],
            }
            for item in cases
            if not item["analysis"]["evidence_clean"]
        ]
        summary = {
            "schema": SCHEMA,
            "stage": stage,
            "seed": STAGE_SEEDS[stage],
            "case_count": len(cases),
            "generation_request_count": len(cases) * 4,
            "generation_request_retries": 0,
            "generation_completion_token_hard_cap": len(cases) * 4 * MAX_TOKENS,
            "max_tokens": MAX_TOKENS,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "thinking": True,
            "tool_choice": "none",
            "concurrency": 1,
            "classifications": classifications,
            "anomaly_reproductions": anomaly_reproductions,
            "controls_pass": controls_pass,
            "escalation_required": escalation_required,
            "clean": controls_pass
            and all(item["analysis"]["evidence_clean"] for item in cases),
            "completed_at_utc": utc_now(),
        }
        if not controls_pass:
            atomic_json(directory / "SUMMARY.failed.json", summary)
            raise DiagnosticError("control gate failed; stage is not sealable")
        seal_stage(directory, summary)
        return summary
    except Exception as error:
        atomic_json(
            directory / "FAILURE.json",
            {
                "schema": SCHEMA,
                "stage": stage,
                "failed_at_utc": utc_now(),
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            },
        )
        raise


def fixture_self_test() -> dict[str, Any]:
    now = utc_now()
    chunks = [
        {
            "id": "x",
            "model": MODEL,
            "choices": [{"delta": {"reasoning_content": "r"}, "finish_reason": None}],
        },
        {
            "id": "x",
            "model": MODEL,
            "choices": [{"delta": {"content": "a"}, "finish_reason": "stop"}],
        },
        {
            "id": "x",
            "model": MODEL,
            "choices": [],
            "usage": {"completion_tokens": 2, "reasoning_tokens": 1},
        },
    ]
    raw = (
        b"".join(b"data: " + json.dumps(item).encode() + b"\n\n" for item in chunks)
        + b"data: [DONE]\n\n"
    )
    reads = [{"offset_start": 0, "offset_end": len(raw), "received_at_utc": now}]
    parsed = parse_sse(raw, reads)
    summary = summarize_chat_stream(parsed)
    if summary["reasoning_content"] != "r" or summary["content"] != "a":
        raise DiagnosticError("stream fixture reconstruction failed")

    shadow_response = {
        "status": 200,
        "json": {
            "model": MODEL,
            "choices": [
                {
                    "message": {"content": "x</think>y", "reasoning_content": None},
                    "finish_reason": "stop",
                    "prompt_token_ids": [1, 2],
                    "logprobs": {
                        "content": [{"token": "x"}, {"token": "</think>"}, {"token": "y"}]
                    },
                    "meta_info": {
                        "output_token_logprobs": [
                            [-1.0, 3, "x"],
                            [-0.1, 4, "</think>"],
                            [-0.2, 5, "y"],
                        ]
                    },
                }
            ],
            "usage": {"completion_tokens": 3},
        },
    }
    shadow = extract_shadow(shadow_response)
    marker_ids = {"think_start": [8], "think_end": [4], "tool_start": [9]}
    parsed_healthy = {
        "content": "y",
        "reasoning_content": "x",
        "finish_reason": "stop",
        "output_token_text": ["x", "</think>", "y"],
        "output_token_logprobs": [-1.0, -0.1, -0.2],
        "usage": {"completion_tokens": 3},
    }
    unseparated_healthy = {
        "content": "x</think>y",
        "reasoning_content": "",
        "finish_reason": "stop",
        "output_token_text": ["x", "</think>", "y"],
        "output_token_logprobs": [-1.0, -0.1, -0.2],
        "usage": {"completion_tokens": 3},
    }
    healthy = classify_case(
        role="control",
        historical_parsed=dict(parsed_healthy),
        raw_parsed=dict(parsed_healthy),
        unseparated=dict(unseparated_healthy),
        shadow=shadow,
        detok_false="x</think>y",
        replay={"reasoning_text": "x", "text": "y"},
        marker_ids=marker_ids,
    )
    omitted_shadow = dict(shadow)
    omitted_shadow["output_token_ids"] = [3]
    omitted_shadow["content"] = "x"
    omitted_shadow["output_token_text"] = ["x"]
    omitted_shadow["output_token_logprobs"] = [-1.0]
    omitted_shadow["usage"] = {"completion_tokens": 1}
    omitted_parsed = {
        "content": "",
        "reasoning_content": "x",
        "finish_reason": "stop",
        "output_token_text": ["x"],
        "output_token_logprobs": [-1.0],
        "usage": {"completion_tokens": 1},
    }
    omitted_unseparated = {
        "content": "x",
        "reasoning_content": "",
        "finish_reason": "stop",
        "output_token_text": ["x"],
        "output_token_logprobs": [-1.0],
        "usage": {"completion_tokens": 1},
    }
    omitted = classify_case(
        role="anomaly",
        historical_parsed=dict(omitted_parsed),
        raw_parsed=dict(omitted_parsed),
        unseparated=dict(omitted_unseparated),
        shadow=omitted_shadow,
        detok_false="x",
        replay={"reasoning_text": "x", "text": ""},
        marker_ids=marker_ids,
    )
    parser_fault = classify_case(
        role="anomaly",
        historical_parsed={
            "content": "",
            "reasoning_content": "xy",
            "finish_reason": "stop",
            "output_token_text": ["x", "</think>", "y"],
            "output_token_logprobs": [-1.0, -0.1, -0.2],
            "usage": {"completion_tokens": 3},
        },
        raw_parsed={
            "content": "",
            "reasoning_content": "xy",
            "finish_reason": "stop",
            "output_token_text": ["x", "</think>", "y"],
            "output_token_logprobs": [-1.0, -0.1, -0.2],
            "usage": {"completion_tokens": 3},
        },
        unseparated=dict(unseparated_healthy),
        shadow=shadow,
        detok_false="x</think>y",
        replay={"reasoning_text": "x", "text": "y"},
        marker_ids=marker_ids,
    )
    mismatch = classify_case(
        role="control",
        historical_parsed=dict(parsed_healthy),
        raw_parsed=dict(parsed_healthy),
        unseparated={
            "content": "different",
            "reasoning_content": "",
            "finish_reason": "stop",
            "output_token_text": ["different"],
            "output_token_logprobs": [-1.0],
            "usage": {"completion_tokens": 3},
        },
        shadow=shadow,
        detok_false="x</think>y",
        replay={"reasoning_text": "x", "text": "y"},
        marker_ids=marker_ids,
    )
    skip_loss_historical = dict(parsed_healthy)
    skip_loss_historical.update({"content": "", "reasoning_content": "xy"})
    skip_loss = classify_case(
        role="anomaly",
        historical_parsed=skip_loss_historical,
        raw_parsed=dict(parsed_healthy),
        unseparated=dict(unseparated_healthy),
        shadow=shadow,
        detok_false="x</think>y",
        replay={"reasoning_text": "x", "text": "y"},
        marker_ids=marker_ids,
    )
    length_historical = dict(parsed_healthy)
    length_historical["finish_reason"] = "length"
    length_raw = dict(parsed_healthy)
    length_raw["finish_reason"] = "length"
    length_unseparated = dict(unseparated_healthy)
    length_unseparated["finish_reason"] = "length"
    length_shadow = dict(shadow)
    length_shadow["finish_reason"] = "length"
    length = classify_case(
        role="anomaly",
        historical_parsed=length_historical,
        raw_parsed=length_raw,
        unseparated=length_unseparated,
        shadow=length_shadow,
        detok_false="x</think>y",
        replay={"reasoning_text": "x", "text": "y"},
        marker_ids=marker_ids,
    )
    expected = {
        "healthy": healthy["classification"],
        "omitted": omitted["classification"],
        "parser_fault": parser_fault["classification"],
        "skip_loss": skip_loss["classification"],
        "length": length["classification"],
        "mismatch": mismatch["classification"],
    }
    if expected != {
        "healthy": "healthy",
        "omitted": "model_omitted_transition",
        "parser_fault": "parser_fault",
        "skip_loss": "historical_skip_special_tokens_loss",
        "length": "inconclusive_finish_reason",
        "mismatch": "invalid",
    }:
        raise DiagnosticError(f"classification fixtures failed: {expected}")
    malformed = raw.removesuffix(b"data: [DONE]\n\n")
    try:
        parse_sse(malformed, reads)
    except DiagnosticError:
        fail_closed = True
    else:
        fail_closed = False
    if not fail_closed:
        raise DiagnosticError("incomplete-stream fixture did not fail closed")
    if length["evidence_clean"] or "32,000" not in (
        length["escalation_recommendation"] or ""
    ):
        raise DiagnosticError("length fixture did not fail closed with 32k escalation")

    historical_request = chat_payload(
        "p", [1, 2], 42, stream=True, separated=True, skip_special_tokens=True, shadow=False
    )
    raw_parsed_request = chat_payload(
        "p", [1, 2], 42, stream=True, separated=True, skip_special_tokens=False, shadow=False
    )
    raw_unseparated_request = chat_payload(
        "p", [1, 2], 42, stream=True, separated=False, skip_special_tokens=False, shadow=False
    )
    shadow_request = chat_payload(
        "p", [1, 2], 42, stream=False, separated=False, skip_special_tokens=False, shadow=True
    )
    validate_request_matrix(
        historical_request,
        raw_parsed_request,
        raw_unseparated_request,
        shadow_request,
    )
    if any(
        request.get("messages") != [{"role": "user", "content": "p"}]
        or request.get("input_ids") != [1, 2]
        for request in (
            historical_request,
            raw_parsed_request,
            raw_unseparated_request,
            shadow_request,
        )
    ):
        raise DiagnosticError("four-arm prompt ID contract fixture failed")
    return {
        "schema": SCHEMA,
        "status": "pass",
        "stream": True,
        "nonstream": True,
        "token_mismatch": True,
        "fail_closed": True,
        "four_arm_request_matrix": True,
        "messages_plus_input_ids": True,
        "length_is_inconclusive": True,
        "classifications": expected,
    }


def socket_denied_preflight() -> dict[str, Any]:
    original = socket.socket

    def denied(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("offline preflight attempted a socket")

    socket.socket = denied  # type: ignore[assignment]
    try:
        result = offline_preflight()
    finally:
        socket.socket = original  # type: ignore[assignment]
    result["socket_denied"] = True
    return result


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--preflight", action="store_true", help="offline, socket-denied provenance check"
    )
    mode.add_argument("--self-test", action="store_true", help="offline fixtures only")
    mode.add_argument(
        "--analyze-only", action="store_true", help="verify and print an already sealed stage"
    )
    parser.add_argument(
        "--endpoint", help="explicit live endpoint origin; never read from environment"
    )
    parser.add_argument("--modal-app-id", help="deployed Modal app ID recorded in provenance")
    parser.add_argument("--stage", choices=("1", "2", "auto"), default="auto")
    parser.add_argument("--request-timeout", type=float, default=7200.0)
    parser.add_argument("--readiness-timeout", type=float, default=7200.0)
    parser.add_argument("--readiness-interval", type=float, default=15.0)
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    if args.preflight:
        print(json.dumps(socket_denied_preflight(), indent=2, sort_keys=True))
        return 0
    if args.self_test:
        print(json.dumps(fixture_self_test(), indent=2, sort_keys=True))
        return 0
    if args.analyze_only:
        if args.stage == "auto":
            raise DiagnosticError("--analyze-only requires --stage 1 or 2")
        print(json.dumps(analyze_stage(int(args.stage)), indent=2, sort_keys=True))
        return 0
    if not args.endpoint:
        raise DiagnosticError("live execution requires explicit --endpoint")
    if not args.modal_app_id or not re.fullmatch(r"ap-[A-Za-z0-9]+", args.modal_app_id):
        raise DiagnosticError("live execution requires a valid --modal-app-id")
    preflight = socket_denied_preflight()
    with exclusive_live_lock():
        client = EndpointClient(args.endpoint, args.request_timeout)
        ready = wait_ready(client, args.readiness_timeout, args.readiness_interval)
        ready.update(
            {
                "endpoint_origin": client.origin,
                "modal_app_id": args.modal_app_id,
                "diagnostic_serve_sha256": preflight["diagnostic_serve_sha256"],
                "runner_sha256": preflight["runner_sha256"],
            }
        )
        if args.stage == "1":
            print(json.dumps(run_stage(client, 1, preflight, ready), indent=2, sort_keys=True))
            return 0
        if args.stage == "2":
            analyze_stage(1)
            print(json.dumps(run_stage(client, 2, preflight, ready), indent=2, sort_keys=True))
            return 0
        stage1 = run_stage(client, 1, preflight, ready)
        result = {"stage_1": stage1, "stage_2_policy": "not_triggered"}
        if stage1["clean"] and stage1["anomaly_reproductions"] < 3:
            result["stage_2"] = run_stage(client, 2, preflight, ready)
            result["stage_2_policy"] = (
                "triggered: clean stage 1 with fewer than 3/6 anomaly reproductions"
            )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr)
        raise
