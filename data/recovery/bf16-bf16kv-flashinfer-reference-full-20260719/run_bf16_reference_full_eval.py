#!/usr/bin/env python3
"""Fail-closed official 800-row BF16/BF16-KV JFBench runner.

The target generation engine and judge/materialization engine are hash-bound to
the independently reviewed gate and the previously validated INT4+DFlash
runner.  Offline validation opens no sockets.  Live mode refuses to issue any
official request unless the reviewed 50-call gate has a verified positive seal.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import stat
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parent
ENGINE_PATH = Path(
    "/home/ec2-user/code/namazu_quality/jfbench/data/recovery/"
    "int4-dflash-streaming-20260717T2100Z/run_int4_dflash_streaming_eval.py"
)
ENGINE_SHA256 = "15e93e999947ea9f94017689c04d121f3eebb6c512b0af80612d104f0989e1d5"
GATE_PATH = Path(
    "/home/ec2-user/code/namazu_quality/jfbench/data/recovery/"
    "bf16-bf16kv-flashinfer-reference-gate-20260719/attempt-2-reviewed/"
    "run_bf16_reference_gate_v2.py"
)
GATE_SHA256 = "0059572053dea9809a4e5198692f41b51164fdf4c4b454ce26a0e4dfd0bde0be"
GATE_ROOT = GATE_PATH.parent
SERVE_PATH = Path(
    "/home/ec2-user/code/namazu/autoinference/deployments/"
    "namazu_bf16_bf16kv_8xb300_reference/serve.py"
)
SERVE_SHA256 = "8e7257fbdff0b315ffa3caa94e35876f5ec49c751ca37b8c308df8c9f4244762"

ENDPOINT = (
    "https://modal-labs-cust-sakana--namazu-bf16-bf16kv-8xb300-"
    "refere-e101ad.us-west.modal.direct"
)
MODEL = "SakanaAI/Namazu-BF16-BF16KV-Reference"
MODEL_SHORT = "Namazu-BF16-BF16KV-FlashInfer-Reference-frozen-v3"
MODAL_APP_ID = "ap-UxtXZ5nKZtnzMoBFZSJjw2"
MODAL_FUNCTION_ID = "fu-cNIUYwofqWysnUiOzPkFRt"
DEPLOYED_CONTAINER_ID = "ta-01KXVVKY5PTC0467FA6BYEJN5R"
SGLANG_COMMIT = "d01bd99bf2d8aadb1b7f8c76ed6ca534337cb6c3"

FROZEN_PATH = Path(
    "/home/ec2-user/code/namazu_quality/jfbench/data/"
    "jfbench_frozen_v3_seed42/test.jsonl.zst"
)
FROZEN_SHA256 = "fa28dca73559e5920774c51b448cb2313456e35890a43e4b243c869ce877967b"
TIERS = (1, 2, 4, 8)
ROWS_PER_TIER = 200
MAX_ATTEMPTS = 3
TARGET_TIMEOUT_SECONDS = 10_800
JUDGE_TIMEOUT_SECONDS = 1_200


class FullEvalError(RuntimeError):
    pass


class FatalEvidenceError(FullEvalError):
    """A complete model response violated the declared evidence contract."""


# Hash-bound imports must never create bytecode beside immutable/forbidden
# dependency sources.  The main script itself is not imported by live mode.
sys.dont_write_bytecode = True


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def import_hash_bound(name: str, path: Path, expected: str) -> Any:
    actual = sha_file(path)
    if actual != expected:
        raise FullEvalError(f"hash-bound dependency changed: {path}: {actual}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise FullEvalError(f"cannot import hash-bound dependency: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


engine = import_hash_bound("bf16_full_eval_engine_bound", ENGINE_PATH, ENGINE_SHA256)
gate = import_hash_bound("bf16_full_eval_gate_bound", GATE_PATH, GATE_SHA256)

# Rebind the validated engine to this isolated run directory and BF16 endpoint.
engine.__file__ = str(Path(__file__).resolve())
engine.RUN_DIR = ROOT
engine.OUTPUT_DIR = ROOT / "results"
engine.FROZEN_PATH = FROZEN_PATH
engine.FROZEN_SHA256 = FROZEN_SHA256
engine.BASE_URL = ENDPOINT
engine.TARGET_API_BASE = f"{ENDPOINT}/v1"
engine.MODEL = MODEL
engine.MODEL_SHORT = MODEL_SHORT
engine.TIERS = TIERS
engine.ROWS_PER_TIER = ROWS_PER_TIER
engine.MAX_CONCURRENCY = 1
engine.MAX_ATTEMPTS = MAX_ATTEMPTS
engine.TARGET_TIMEOUT_SECONDS = TARGET_TIMEOUT_SECONDS
engine.JUDGE_TIMEOUT_SECONDS = JUDGE_TIMEOUT_SECONDS
engine.CONFIG_PATH = ROOT / "CONFIG.json"
engine.STATE_PATH = ROOT / "STATE.json"
engine.PID_PATH = ROOT / "RUNNER_PID.json"
engine.LOCK_PATH = ROOT / "runner.lock"
engine.LAUNCH_DIR = ROOT / "launches"

# No model seed is sent.  Messages are the sole prompt input; input_ids is
# intentionally absent.  Prompt/output IDs are response-side evidence only.
engine.REQUEST_PARAMETERS = {
    "temperature": 0.6,
    "top_p": 0.95,
    "max_tokens": 32_000,
    "n": 1,
    "frequency_penalty": 0,
    "presence_penalty": 0,
    "tool_choice": "none",
    "chat_template_kwargs": {"thinking": True},
    "separate_reasoning": True,
    "stream_reasoning": True,
    "skip_special_tokens": False,
    "logprobs": True,
    "top_logprobs": 0,
    "stream": False,
    "return_meta_info": True,
    "return_prompt_token_ids": True,
}
engine.TARGET_CONFIG = engine.jf_eval.ModelConfig(
    provider="vllm",
    model=MODEL,
    model_short=MODEL_SHORT,
    extra_body={
        "base_url": engine.TARGET_API_BASE,
        "api_key": "unused",
        "timeout": TARGET_TIMEOUT_SECONDS,
        "temperature": 0.6,
        "top_p": 0.95,
        "max_tokens": 32_000,
        "chat_template_kwargs": {"thinking": True},
    },
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def static_contract() -> dict[str, Any]:
    return {
        "schema": "bf16-reference-official-jfbench-contract-v1",
        "frozen_dataset": {
            "path": str(FROZEN_PATH),
            "sha256": FROZEN_SHA256,
            "tiers": list(TIERS),
            "rows_per_tier": ROWS_PER_TIER,
        },
        "positive_gate_required_before_any_official_request": {
            "reviewed_runner": str(GATE_PATH),
            "reviewed_runner_sha256": GATE_SHA256,
            "required_outcome": "complete",
            "required_decision": "PROCEED_TO_OFFICIAL_800_JFBENCH",
            "required_endpoint": ENDPOINT,
            "required_model": MODEL,
            "required_completed_calls": 50,
        },
        "generation": {
            "endpoint": f"{ENDPOINT}/v1/chat/completions",
            "model": MODEL,
            "request_count": 800,
            "serial_concurrency": 1,
            "transport_attempts_max": MAX_ATTEMPTS,
            "selection": "earliest complete HTTP-200 JSON delivery",
            "retry_only": "transport/non-200/invalid-JSON delivery failure",
            "never_retry_for": [
                "empty final content",
                "finish_reason=length",
                "model output behavior",
                "model identity mismatch",
                "parser/evidence mismatch",
            ],
            "prompt_input": "messages-only; input_ids absent",
            "model_seed": "absent",
            "parameters": engine.REQUEST_PARAMETERS,
            "raw_response": "immutable response envelope plus exact body bytes",
            "same_response_evidence": [
                "parsed content and reasoning_content",
                "exact output token IDs",
                "response prompt_token_ids",
                "finish/matched-stop/count invariants",
                "joint token-ID decode and conservative Kimi parser comparison",
            ],
            "parser_policy": (
                "exact or boundary-whitespace equivalence accepted; parser_inconclusive, "
                "forbidden tool marker, count/prompt/model mismatch halt the run"
            ),
        },
        "deployment": {
            "modal_app_id": MODAL_APP_ID,
            "modal_function_id": MODAL_FUNCTION_ID,
            "observed_container_at_deploy": DEPLOYED_CONTAINER_ID,
            "serve_path": str(SERVE_PATH),
            "serve_sha256": SERVE_SHA256,
            "sglang_commit": SGLANG_COMMIT,
            "checkpoint": "cust-sakana:kimi-k2.6:/bf16/Namazu_Kimi_BF16",
            "weights": "bfloat16",
            "kv_cache": "bfloat16",
            "attention_backend": "flashinfer",
            "moe_runner_backend": "triton",
            "gpu": "8xB300",
        },
        "judge": {
            "phase": "per tier after immutable target generation",
            "endpoint": engine.JUDGE_BASE_URL,
            "model": engine.JUDGE_MODEL,
            "reasoning_effort": "medium",
            "with_generate": False,
            "hard_target_network_guard": True,
        },
        "bound_implementation": {
            "runner": str(Path(__file__).resolve()),
            "generation_judge_engine": str(ENGINE_PATH),
            "generation_judge_engine_sha256": ENGINE_SHA256,
            "evidence_extractor": str(GATE_PATH),
            "evidence_extractor_sha256": GATE_SHA256,
        },
    }


def verify_positive_gate() -> dict[str, Any]:
    if sha_file(GATE_PATH) != GATE_SHA256:
        raise FullEvalError("reviewed gate runner hash changed")
    verified = gate.verify_live_seal()
    result_path = GATE_ROOT / "live-run" / "RESULT.json"
    anchor_path = GATE_ROOT / "LIVE_ANCHOR.json"
    if not result_path.is_file() or not anchor_path.is_file():
        raise FullEvalError("positive reviewed gate result/anchor is absent")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    decision = (result.get("gate") or {}).get("decision")
    if (
        verified.get("outcome") != "complete"
        or not (result.get("gate") or {}).get("proceed")
        or decision != "PROCEED_TO_OFFICIAL_800_JFBENCH"
        or result.get("endpoint_origin") != ENDPOINT
        or result.get("model") != MODEL
        or result.get("chat_calls_started") != 50
        or result.get("chat_calls_completed") != 50
        or result.get("serial_concurrency") != 1
        or result.get("retries") != 0
        or result.get("judge_calls") != 0
    ):
        raise FullEvalError("reviewed gate is not a positive exact-endpoint gate")
    return {
        "verification": verified,
        "result_path": str(result_path),
        "result_sha256": sha_file(result_path),
        "anchor_path": str(anchor_path),
        "anchor_sha256": sha_file(anchor_path),
        "decision": decision,
        "completed_calls": 50,
        "endpoint": ENDPOINT,
        "model": MODEL,
    }


def generation_dir(tier: int) -> Path:
    return engine.tier_dir(tier) / "generation"


def prefix(tier: int, index: int, attempt: int) -> Path:
    return generation_dir(tier) / f"index-{index:03d}-attempt-{attempt}"


def start_path(tier: int, index: int, attempt: int) -> Path:
    return prefix(tier, index, attempt).with_name(
        prefix(tier, index, attempt).name + "-started.json"
    )


def request_path(tier: int, index: int, attempt: int) -> Path:
    return prefix(tier, index, attempt).with_name(
        prefix(tier, index, attempt).name + "-request.body"
    )


def envelope_path(tier: int, index: int, attempt: int) -> Path:
    return prefix(tier, index, attempt).with_name(
        prefix(tier, index, attempt).name + "-response-envelope.json"
    )


def body_path(tier: int, index: int, attempt: int) -> Path:
    return prefix(tier, index, attempt).with_name(
        prefix(tier, index, attempt).name + "-response.body"
    )


def ids_path(tier: int, index: int, attempt: int) -> Path:
    return prefix(tier, index, attempt).with_name(
        prefix(tier, index, attempt).name + "-output-token-ids.json"
    )


def attempt_path(tier: int, index: int, attempt: int) -> Path:
    return prefix(tier, index, attempt).with_suffix(".json")


def selected_path(tier: int, index: int) -> Path:
    return generation_dir(tier) / f"index-{index:03d}-selected.json"


engine.start_path = start_path
engine.attempt_path = attempt_path
engine.selected_path = selected_path


def write_once(path: Path, payload: bytes) -> None:
    if path.exists():
        if path.read_bytes() != payload:
            raise FullEvalError(f"immutable file differs: {path}")
        return
    engine.atomic_create_bytes(path, payload)


def payload_for(row: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": str(row["prompt"])}],
        **engine.REQUEST_PARAMETERS,
    }
    if "seed" in payload or "input_ids" in payload:
        raise FullEvalError("official payload unexpectedly contains seed/input_ids")
    return payload


_tokenizer: Any | None = None


def tokenizer() -> Any:
    global _tokenizer
    if _tokenizer is None:
        _tokenizer, _info = gate.base.load_tokenizer()
    return _tokenizer


def prompt_ids_for(prompt: str) -> list[int]:
    _rendered, ids = gate.base.local_prompt_ids(tokenizer(), prompt)
    return ids


def safe_response_headers(headers: Any) -> dict[str, str]:
    allowed = {
        "content-type",
        "content-length",
        "date",
        "server",
        "x-request-id",
        "modal-request-id",
        "x-modal-request-id",
    }
    return {
        str(key).lower(): str(value)
        for key, value in headers.items()
        if str(key).lower() in allowed
    }


def finalize_envelope(
    tier: int,
    index: int,
    attempt: int,
    identity: dict[str, Any],
    started: dict[str, Any],
) -> dict[str, Any]:
    env_file = envelope_path(tier, index, attempt)
    envelope = engine.read_json(env_file)
    if envelope.get("schema") != "bf16-reference-response-envelope-v1":
        raise FullEvalError(f"response envelope schema mismatch: {env_file}")
    raw = base64.b64decode(envelope.get("body_base64", ""), validate=True)
    if sha_bytes(raw) != envelope.get("body_sha256"):
        raise FullEvalError(f"response envelope body hash mismatch: {env_file}")
    raw_file = body_path(tier, index, attempt)
    write_once(raw_file, raw)
    common = {
        "schema": "bf16-reference-attempt-final-v1",
        **identity,
        "attempt_number": attempt,
        "request": engine.request_identity(),
        "start_path": str(start_path(tier, index, attempt).relative_to(ROOT)),
        "start_file_sha256": sha_file(start_path(tier, index, attempt)),
        "request_path": str(request_path(tier, index, attempt).relative_to(ROOT)),
        "request_file_sha256": sha_file(request_path(tier, index, attempt)),
        "response_envelope_path": str(env_file.relative_to(ROOT)),
        "response_envelope_sha256": sha_file(env_file),
        "response_body_path": str(raw_file.relative_to(ROOT)),
        "response_body_sha256": sha_file(raw_file),
        "started_at_utc": started["started_at_utc"],
        "completed_at_utc": utc_now(),
        "http_status": envelope.get("http_status"),
        "response_headers": envelope.get("headers"),
        "transport_complete": True,
    }
    if envelope.get("http_status") != 200:
        return {
            **common,
            "status": "transport_failed",
            "successfully_delivered": False,
            "complete_delivery": False,
            "fatal_evidence": False,
            "error": {
                "type": "HTTPStatusError",
                "message": f"HTTP {envelope.get('http_status')}",
            },
        }
    try:
        response = json.loads(raw)
    except Exception as exc:
        return {
            **common,
            "status": "transport_failed",
            "successfully_delivered": False,
            "complete_delivery": False,
            "fatal_evidence": False,
            "error": {"type": type(exc).__name__, "message": str(exc)},
        }
    if not isinstance(response, dict):
        return {
            **common,
            "status": "transport_failed",
            "successfully_delivered": False,
            "complete_delivery": False,
            "fatal_evidence": False,
            "error": {"type": "TypeError", "message": "JSON body is not an object"},
        }
    prompt_ids = started.get("expected_prompt_token_ids")
    if not isinstance(prompt_ids, list) or not all(type(value) is int for value in prompt_ids):
        raise FullEvalError(f"start record lacks exact expected prompt IDs: {env_file}")
    try:
        analysis = gate.extract_and_analyze_v2(
            response, MODEL, prompt_ids, tokenizer()
        )
    except Exception as exc:
        return {
            **common,
            "status": "fatal_evidence_error",
            "successfully_delivered": False,
            "complete_delivery": True,
            "fatal_evidence": True,
            "error": {"type": type(exc).__name__, "message": str(exc)},
        }
    output_ids = analysis.pop("exact_output_token_ids")
    output_file = ids_path(tier, index, attempt)
    write_once(output_file, canonical_json_bytes(output_ids))
    classification = analysis["classification"]
    fatal = classification in {"parser_inconclusive", "forbidden_tool_marker"}
    parsed = analysis["parsed_channels"]
    content = parsed["content"]
    reasoning = parsed["reasoning_content"]
    response_metadata = {
        key: response.get(key)
        for key in ("id", "created", "model", "system_fingerprint", "object")
        if response.get(key) is not None
    }
    return {
        **common,
        "status": "fatal_evidence_error" if fatal else "successfully_delivered",
        "successfully_delivered": not fatal,
        "complete_delivery": True,
        "fatal_evidence": fatal,
        "evidence_classification": classification,
        "evidence": analysis,
        "output_token_ids_path": str(output_file.relative_to(ROOT)),
        "output_token_ids_file_sha256": sha_file(output_file),
        "response_metadata": response_metadata,
        "finish_reason": analysis["finish_reason"],
        "usage": analysis["usage"],
        "content": content,
        "content_sha256": engine.sha256_text(content),
        "jfbench_response": content.strip(),
        "jfbench_response_sha256": engine.sha256_text(content.strip()),
        "reasoning_content": reasoning,
        "reasoning_content_sha256": engine.sha256_text(reasoning),
        "error": (
            {
                "type": "FatalEvidenceClassification",
                "message": classification,
            }
            if fatal
            else None
        ),
    }


def validate_attempt_record(
    record: dict[str, Any], identity: dict[str, Any], path: Path
) -> None:
    for key, expected in identity.items():
        if record.get(key) != expected:
            raise FullEvalError(f"attempt identity mismatch {key}: {path}")
    if record.get("request") != engine.request_identity():
        raise FullEvalError(f"attempt request identity mismatch: {path}")


def validate_attempt_links(record: dict[str, Any], path: Path) -> None:
    """Re-hash every immutable edge before an attempt can be selected/sealed."""
    for path_key, hash_key in (
        ("start_path", "start_file_sha256"),
        ("request_path", "request_file_sha256"),
        ("response_envelope_path", "response_envelope_sha256"),
        ("response_body_path", "response_body_sha256"),
        ("output_token_ids_path", "output_token_ids_file_sha256"),
    ):
        relative = record.get(path_key)
        expected = record.get(hash_key)
        if relative is None and expected is None:
            continue
        if not isinstance(relative, str) or not isinstance(expected, str):
            raise FullEvalError(f"incomplete immutable edge {path_key}: {path}")
        candidate = Path(relative)
        if (
            candidate.is_absolute()
            or not candidate.parts
            or ".." in candidate.parts
            or candidate.parts[0] in {"", "."}
        ):
            raise FullEvalError(f"unsafe immutable edge {path_key}: {path}")
        target = ROOT.joinpath(*candidate.parts)
        try:
            target.resolve(strict=True).relative_to(ROOT.resolve(strict=True))
        except ValueError as exc:
            raise FullEvalError(f"unsafe immutable edge {path_key}: {path}") from exc
        ancestors = []
        parent = target.parent
        while parent != ROOT:
            ancestors.append(parent)
            if ROOT not in parent.parents:
                raise FullEvalError(f"unsafe immutable edge parent {path_key}: {path}")
            parent = parent.parent
        if (
            not target.is_file()
            or target.is_symlink()
            or any(parent.is_symlink() for parent in ancestors)
            or sha_file(target) != expected
        ):
            raise FullEvalError(f"immutable edge hash mismatch {path_key}: {path}")
    envelope_relative = record.get("response_envelope_path")
    body_relative = record.get("response_body_path")
    if envelope_relative is not None:
        envelope = engine.read_json(ROOT / str(envelope_relative))
        raw = base64.b64decode(envelope.get("body_base64", ""), validate=True)
        if (
            sha_bytes(raw) != envelope.get("body_sha256")
            or body_relative is None
            or (ROOT / str(body_relative)).read_bytes() != raw
        ):
            raise FullEvalError(f"envelope/raw-body binding mismatch: {path}")


def numbered(tier: int, index: int, suffix: str) -> dict[int, Path]:
    directory = generation_dir(tier)
    stem = f"index-{index:03d}-attempt-"
    found: dict[int, Path] = {}
    for path in directory.glob(f"{stem}*{suffix}"):
        if suffix == ".json" and (
            path.name.endswith("-started.json")
            or path.name.endswith("-response-envelope.json")
            or path.name.endswith("-output-token-ids.json")
        ):
            continue
        number = path.name[len(stem) : -len(suffix)]
        if not number.isdigit() or int(number) in found:
            raise FullEvalError(f"malformed/duplicate attempt path: {path}")
        found[int(number)] = path
    return found


def load_attempts(
    tier: int,
    index: int,
    identity: dict[str, Any],
    *,
    repair_interrupted: bool,
) -> list[dict[str, Any]]:
    starts = numbered(tier, index, "-started.json")
    finals = numbered(tier, index, ".json")
    numbers = sorted(starts)
    if numbers != list(range(1, len(numbers) + 1)) or set(finals) - set(starts):
        raise FullEvalError(f"non-contiguous attempt evidence n={tier} index={index}")
    for number in numbers:
        start = engine.read_json(starts[number])
        validate_attempt_record(start, identity, starts[number])
        if start.get("schema") != "bf16-reference-attempt-start-v1":
            raise FullEvalError(f"start schema mismatch: {starts[number]}")
        validate_attempt_links(start, starts[number])
        if number not in finals and repair_interrupted:
            if envelope_path(tier, index, number).is_file():
                record = finalize_envelope(tier, index, number, identity, start)
            else:
                record = {
                    "schema": "bf16-reference-attempt-final-v1",
                    **identity,
                    "attempt_number": number,
                    "request": engine.request_identity(),
                    "start_path": str(starts[number].relative_to(ROOT)),
                    "start_file_sha256": sha_file(starts[number]),
                    "request_path": str(request_path(tier, index, number).relative_to(ROOT)),
                    "request_file_sha256": sha_file(request_path(tier, index, number)),
                    "started_at_utc": start["started_at_utc"],
                    "completed_at_utc": utc_now(),
                    "status": "interrupted_before_response_receipt",
                    "successfully_delivered": False,
                    "complete_delivery": False,
                    "fatal_evidence": False,
                    "error": {
                        "type": "InterruptedAttempt",
                        "message": "no immutable response envelope was committed",
                    },
                }
            engine.atomic_create_json(attempt_path(tier, index, number), record)
            finals[number] = attempt_path(tier, index, number)
    records = []
    for number in sorted(finals):
        record = engine.read_json(finals[number])
        validate_attempt_record(record, identity, finals[number])
        if record.get("schema") != "bf16-reference-attempt-final-v1":
            raise FullEvalError(f"final schema mismatch: {finals[number]}")
        if record.get("attempt_number") != number:
            raise FullEvalError(f"attempt number mismatch: {finals[number]}")
        if record.get("start_file_sha256") != sha_file(starts[number]):
            raise FullEvalError(f"start hash mismatch: {finals[number]}")
        validate_attempt_links(record, finals[number])
        if record.get("fatal_evidence"):
            raise FatalEvidenceError(
                f"sealed fatal evidence n={tier} index={index} attempt={number}: "
                f"{record.get('error')}"
            )
        records.append(record)
    return records


def make_selected(tier: int, successful: dict[str, Any]) -> dict[str, Any]:
    index = int(successful["prompt_index"])
    attempt = int(successful["attempt_number"])
    source = attempt_path(tier, index, attempt)
    return {
        "schema": "bf16-reference-selected-v1",
        "selection_rule": "earliest complete HTTP-200 JSON delivery; content-blind",
        "n_constraints": tier,
        "prompt_index": index,
        "data_id": successful["data_id"],
        "prompt_sha256": successful["prompt_sha256"],
        "selected_attempt_number": attempt,
        "attempt_path": str(source.relative_to(ROOT)),
        "attempt_file_sha256": sha_file(source),
        "response": successful["jfbench_response"],
        "response_sha256": successful["jfbench_response_sha256"],
        "raw_content_sha256": successful["content_sha256"],
        "reasoning_content": successful["reasoning_content"],
        "reasoning_content_sha256": successful["reasoning_content_sha256"],
        "finish_reason": successful["finish_reason"],
        "usage": successful["usage"],
        "http_status": successful["http_status"],
        "response_metadata": successful["response_metadata"],
        "response_body_path": successful["response_body_path"],
        "response_body_sha256": successful["response_body_sha256"],
        "output_token_ids_path": successful["output_token_ids_path"],
        "output_token_ids_file_sha256": successful["output_token_ids_file_sha256"],
        "evidence_classification": successful["evidence_classification"],
        "evidence": successful["evidence"],
        "selected_at_utc": utc_now(),
    }


def validate_selected(
    tier: int,
    index: int,
    row: dict[str, Any],
    *,
    repair_interrupted: bool,
) -> dict[str, Any] | None:
    identity = engine.expected_identity(tier, index, row)
    attempts = load_attempts(
        tier, index, identity, repair_interrupted=repair_interrupted
    )
    successes = [item for item in attempts if item.get("successfully_delivered") is True]
    earliest = successes[0] if successes else None
    path = selected_path(tier, index)
    if not path.exists():
        if earliest is None:
            return None
        engine.atomic_create_json(path, make_selected(tier, earliest))
    selected = engine.read_json(path)
    if earliest is None:
        raise FullEvalError(f"selection has no successful attempt: {path}")
    canonical = make_selected(tier, earliest)
    for key, value in canonical.items():
        if key != "selected_at_utc" and selected.get(key) != value:
            raise FullEvalError(f"selection is not earliest complete delivery: {path}: {key}")
    if engine.sha256_text(str(selected["response"])) != selected["response_sha256"]:
        raise FullEvalError(f"selected response hash mismatch: {path}")
    return selected


engine.load_attempts = load_attempts
engine.make_selected = make_selected
engine.validate_selected = validate_selected


def completion_details(selected: dict[str, Any]) -> dict[str, Any]:
    metadata = selected.get("response_metadata") or {}
    return {
        "id": metadata.get("id"),
        "object": metadata.get("object", "chat.completion"),
        "created": metadata.get("created"),
        "model": metadata.get("model", MODEL),
        "choices": [
            {
                "index": 0,
                "finish_reason": selected["finish_reason"],
                "message": {
                    "role": "assistant",
                    "content": selected["response"],
                    "reasoning_content": selected.get("reasoning_content") or "",
                },
            }
        ],
        "usage": selected.get("usage"),
        "same_response_evidence": {
            "transport": "nonstream",
            "selection_rule": selected["selection_rule"],
            "attempt_path": selected["attempt_path"],
            "attempt_file_sha256": selected["attempt_file_sha256"],
            "response_body_path": selected["response_body_path"],
            "response_body_sha256": selected["response_body_sha256"],
            "output_token_ids_path": selected["output_token_ids_path"],
            "output_token_ids_file_sha256": selected[
                "output_token_ids_file_sha256"
            ],
            "evidence_classification": selected["evidence_classification"],
        },
    }


engine.completion_details = completion_details


async def one_attempt(
    session: Any,
    tier: int,
    index: int,
    row: dict[str, Any],
    attempt_number: int,
) -> dict[str, Any]:
    identity = engine.expected_identity(tier, index, row)
    payload = payload_for(row)
    request_bytes = canonical_json_bytes(payload)
    request_file = request_path(tier, index, attempt_number)
    write_once(request_file, request_bytes)
    expected_prompt_ids = prompt_ids_for(str(row["prompt"]))
    started = {
        "schema": "bf16-reference-attempt-start-v1",
        **identity,
        "attempt_number": attempt_number,
        "started_at_utc": utc_now(),
        "request": engine.request_identity(),
        "request_path": str(request_file.relative_to(ROOT)),
        "request_file_sha256": sha_file(request_file),
        "expected_prompt_token_ids": expected_prompt_ids,
        "expected_prompt_token_ids_sha256": sha_bytes(
            canonical_json_bytes(expected_prompt_ids)
        ),
        "status": "started",
    }
    start_file = start_path(tier, index, attempt_number)
    engine.atomic_create_json(start_file, started)
    engine.set_state(
        last_attempt={
            "tier": tier,
            "index": index,
            "attempt": attempt_number,
            "status": "started",
        }
    )
    began = time.monotonic()
    try:
        async with session.post(
            f"{ENDPOINT}/v1/chat/completions",
            data=request_bytes,
            headers={"Accept": "application/json", "Content-Type": "application/json"},
        ) as response:
            raw = await response.read()
            envelope = {
                "schema": "bf16-reference-response-envelope-v1",
                "received_at_utc": utc_now(),
                "elapsed_seconds": time.monotonic() - began,
                "http_status": response.status,
                "headers": safe_response_headers(response.headers),
                "body_length": len(raw),
                "body_sha256": sha_bytes(raw),
                "body_base64": base64.b64encode(raw).decode("ascii"),
            }
            engine.atomic_create_json(
                envelope_path(tier, index, attempt_number), envelope
            )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        record = {
            "schema": "bf16-reference-attempt-final-v1",
            **identity,
            "attempt_number": attempt_number,
            "request": engine.request_identity(),
            "start_path": str(start_file.relative_to(ROOT)),
            "start_file_sha256": sha_file(start_file),
            "request_path": str(request_file.relative_to(ROOT)),
            "request_file_sha256": sha_file(request_file),
            "started_at_utc": started["started_at_utc"],
            "completed_at_utc": utc_now(),
            "elapsed_seconds": time.monotonic() - began,
            "status": "transport_failed",
            "successfully_delivered": False,
            "complete_delivery": False,
            "fatal_evidence": False,
            "error": {"type": type(exc).__name__, "message": str(exc)},
        }
    else:
        record = finalize_envelope(
            tier, index, attempt_number, identity, started
        )
        record["elapsed_seconds"] = time.monotonic() - began
    final_file = attempt_path(tier, index, attempt_number)
    engine.atomic_create_json(final_file, record)
    engine.set_state(
        last_attempt={
            "tier": tier,
            "index": index,
            "attempt": attempt_number,
            "status": record["status"],
            "finish_reason": record.get("finish_reason"),
            "attempt_file_sha256": sha_file(final_file),
        }
    )
    if record.get("fatal_evidence"):
        raise FatalEvidenceError(
            f"n={tier} index={index} complete response failed evidence: {record['error']}"
        )
    return record


engine.one_attempt = one_attempt


def generation_manifest_path(tier: int) -> Path:
    return generation_dir(tier) / "SHA256SUMS"


def generation_seal_path(tier: int) -> Path:
    return generation_dir(tier) / "_GENERATION_COMPLETE.json"


def validate_generation_root(tier: int) -> Path:
    tier_root = engine.tier_dir(tier)
    directory = generation_dir(tier)
    if (
        not tier_root.is_dir()
        or tier_root.is_symlink()
        or not directory.is_dir()
        or directory.is_symlink()
    ):
        raise FullEvalError(f"n={tier} generation root is missing/unsafe")
    try:
        directory.resolve(strict=True).relative_to(ROOT.resolve(strict=True))
    except ValueError as exc:
        raise FullEvalError(f"n={tier} generation root escapes run directory") from exc
    symlinks = [path for path in directory.rglob("*") if path.is_symlink()]
    if symlinks:
        raise FullEvalError(f"n={tier} generation evidence contains symlinks: {symlinks}")
    return directory


def parse_manifest(path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split("  ", 1)
        if len(parts) != 2 or len(parts[0]) != 64 or parts[1] in entries:
            raise FullEvalError(f"invalid manifest line: {line!r}")
        int(parts[0], 16)
        candidate = Path(parts[1])
        if candidate.is_absolute() or ".." in candidate.parts:
            raise FullEvalError(f"unsafe manifest path: {parts[1]}")
        entries[parts[1]] = parts[0]
    return entries


def verify_generation_manifest(tier: int) -> dict[str, str]:
    directory = validate_generation_root(tier)
    manifest = generation_manifest_path(tier)
    if not manifest.is_file() or manifest.is_symlink():
        raise FullEvalError(f"n={tier} generation manifest is absent/unsafe")
    entries = parse_manifest(manifest)
    excluded = {manifest, generation_seal_path(tier)}
    actual = {
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*")
        if path.is_file() and path not in excluded
    }
    if actual != set(entries):
        raise FullEvalError(f"n={tier} generation file set changed")
    for name, digest in entries.items():
        if sha_file(directory / name) != digest:
            raise FullEvalError(f"n={tier} generation hash mismatch: {name}")
    return entries


def verify_generation_seal(
    tier: int, *, require_read_only_modes: bool = True
) -> dict[str, Any]:
    directory = generation_dir(tier)
    manifest = generation_manifest_path(tier)
    seal_file = generation_seal_path(tier)
    entries = verify_generation_manifest(tier)
    if not seal_file.is_file() or seal_file.is_symlink():
        raise FullEvalError(f"n={tier} generation seal is absent/unsafe")
    seal = engine.read_json(seal_file)
    gate_proof = verify_positive_gate()
    if (
        seal.get("schema") != "bf16-reference-generation-seal-v1"
        or seal.get("status") != "complete"
        or seal.get("tier") != tier
        or seal.get("selected_count") != ROWS_PER_TIER
        or seal.get("manifest_sha256") != sha_file(manifest)
        or seal.get("manifested_file_count") != len(entries)
        or seal.get("runner_sha256") != sha_file(Path(__file__).resolve())
        or seal.get("config_sha256") != sha_file(engine.CONFIG_PATH)
        or seal.get("positive_gate_result_sha256") != gate_proof["result_sha256"]
        or seal.get("positive_gate_anchor_sha256") != gate_proof["anchor_sha256"]
    ):
        raise FullEvalError(f"n={tier} generation seal semantics mismatch")
    if require_read_only_modes:
        for path in [directory, *directory.rglob("*")]:
            expected_mode = 0o555 if path.is_dir() else 0o444
            if path.is_symlink() or stat.S_IMODE(path.stat().st_mode) != expected_mode:
                raise FullEvalError(
                    f"n={tier} generation evidence mode changed: {path}"
                )
    return seal


def seal_generation(tier: int, selected: dict[int, dict[str, Any]]) -> dict[str, Any]:
    if set(selected) != set(range(ROWS_PER_TIER)):
        raise FullEvalError(f"n={tier} cannot seal incomplete generation")
    directory = validate_generation_root(tier)
    manifest = generation_manifest_path(tier)
    seal_file = generation_seal_path(tier)
    if seal_file.exists() and not manifest.exists():
        raise FullEvalError(f"n={tier} seal exists without generation manifest")
    if not manifest.exists():
        files = sorted(path for path in directory.rglob("*") if path.is_file())
        lines = [
            f"{sha_file(path)}  {path.relative_to(directory).as_posix()}"
            for path in files
        ]
        engine.atomic_create_bytes(
            manifest, ("\n".join(lines) + "\n").encode("utf-8")
        )
    entries = verify_generation_manifest(tier)
    gate_proof = verify_positive_gate()
    if not seal_file.exists():
        # Recoverable derived-seal window: the manifest already binds every
        # response-evidence byte, so recreating only its seal is content-free.
        seal = {
            "schema": "bf16-reference-generation-seal-v1",
            "status": "complete",
            "sealed_at_utc": utc_now(),
            "tier": tier,
            "selected_count": ROWS_PER_TIER,
            "manifest_sha256": sha_file(manifest),
            "manifested_file_count": len(entries),
            "runner_sha256": sha_file(Path(__file__).resolve()),
            "config_sha256": sha_file(engine.CONFIG_PATH),
            "positive_gate_result_sha256": gate_proof["result_sha256"],
            "positive_gate_anchor_sha256": gate_proof["anchor_sha256"],
        }
        engine.atomic_create_json(seal_file, seal)
    # A crash after seal creation or during chmod is safely recoverable: verify
    # all bytes and semantic bindings first, then idempotently finish modes.
    verify_generation_seal(tier, require_read_only_modes=False)
    for path in directory.rglob("*"):
        if path.is_symlink():
            raise FullEvalError(f"n={tier} generation evidence contains symlink: {path}")
        os.chmod(path, 0o555 if path.is_dir() else 0o444)
    os.chmod(directory, 0o555)
    return verify_generation_seal(tier)


async def generate_tier(
    tier: int, rows: list[dict[str, Any]]
) -> dict[int, dict[str, Any]]:
    # This check is local-only and happens before every tier's first request.
    verify_positive_gate()
    selected = engine.prepare_tier_state(tier, rows)
    engine.STATE["tier_selected_counts"][str(tier)] = len(selected)
    engine.set_state(stage="target_generation", current_tier=tier)
    if len(selected) == ROWS_PER_TIER:
        seal_generation(tier, selected)
        return selected
    proof = engine.endpoint_preflight()
    engine.STATE["exclusive_endpoint_checks"].append({"tier": tier, **proof})
    engine.set_state(stage="target_generation", current_tier=tier)
    timeout = engine.aiohttp.ClientTimeout(
        total=TARGET_TIMEOUT_SECONDS,
        connect=120,
        sock_connect=120,
        sock_read=TARGET_TIMEOUT_SECONDS,
    )
    connector = engine.aiohttp.TCPConnector(limit=1, limit_per_host=1)
    semaphore = asyncio.Semaphore(1)
    async with engine.aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        for index, row in enumerate(rows):
            if index not in selected:
                selected[index] = await engine.generate_index(
                    session, semaphore, tier, index, row
                )
    selected = engine.prepare_tier_state(tier, rows)
    if len(selected) != ROWS_PER_TIER:
        raise FullEvalError(f"n={tier} generation has {len(selected)}/200 selections")
    seal_generation(tier, selected)
    return selected


engine.generate_tier = generate_tier


_original_materialize = engine.materialize_tier


def materialize_tier(
    tier: int,
    raw_rows: list[dict[str, Any]],
    dataset: list[Any],
    selected: dict[int, dict[str, Any]],
) -> tuple[list[str], dict[str, Any]]:
    generation_seal = verify_generation_seal(tier)
    responses, provenance = _original_materialize(
        tier, raw_rows, dataset, selected
    )
    gate_proof = verify_positive_gate()
    provenance["schema_profile"] = "bf16-reference-tier-provenance-v1"
    provenance["generation"]["transport"] = "nonstream same-response evidence"
    provenance["generation"]["messages_only"] = True
    provenance["generation"]["model_seed"] = "absent"
    provenance["generation"]["generation_manifest_sha256"] = generation_seal[
        "manifest_sha256"
    ]
    provenance["positive_gate"] = gate_proof
    provenance["deployment"] = static_contract()["deployment"]
    engine.atomic_write_json(engine.provenance_path(tier), provenance)
    return responses, provenance


engine.materialize_tier = materialize_tier


_original_load_or_materialize = engine.load_or_materialize_tier


def load_or_materialize_tier(
    tier: int,
    raw_rows: list[dict[str, Any]],
    dataset: list[Any],
    selected: dict[int, dict[str, Any]],
) -> tuple[list[str], dict[str, Any], bool]:
    responses, provenance, evaluated = _original_load_or_materialize(
        tier, raw_rows, dataset, selected
    )
    generation_seal = verify_generation_seal(tier)
    gate_proof = verify_positive_gate()
    expected_profile = "bf16-reference-tier-provenance-v1"
    if provenance.get("schema_profile") is None:
        # Safe derivation recovery: the inherited engine may have atomically
        # materialized its base provenance just before process interruption.
        provenance["schema_profile"] = expected_profile
        provenance["generation"]["transport"] = "nonstream same-response evidence"
        provenance["generation"]["messages_only"] = True
        provenance["generation"]["model_seed"] = "absent"
        provenance["generation"]["generation_manifest_sha256"] = generation_seal[
            "manifest_sha256"
        ]
        provenance["positive_gate"] = gate_proof
        provenance["deployment"] = static_contract()["deployment"]
        engine.atomic_write_json(engine.provenance_path(tier), provenance)
    elif (
        provenance.get("schema_profile") != expected_profile
        or provenance.get("generation", {}).get("generation_manifest_sha256")
        != generation_seal["manifest_sha256"]
        or provenance.get("positive_gate", {}).get("result_sha256")
        != gate_proof["result_sha256"]
        or provenance.get("positive_gate", {}).get("anchor_sha256")
        != gate_proof["anchor_sha256"]
        or provenance.get("deployment") != static_contract()["deployment"]
    ):
        raise FullEvalError(f"n={tier} BF16 provenance binding mismatch")
    return responses, provenance, evaluated


engine.load_or_materialize_tier = load_or_materialize_tier


_original_validate_final = engine.validate_final


def validate_final(*args: Any, **kwargs: Any) -> dict[str, Any]:
    tier = int(args[0] if args else kwargs["tier"])
    verify_generation_seal(tier)
    verify_positive_gate()
    audit = _original_validate_final(*args, **kwargs)
    audit["schema_profile"] = "bf16-reference-tier-audit-v1"
    audit["generation_evidence_seal_verified"] = True
    audit["positive_gate_verified"] = True
    engine.atomic_write_json(engine.audit_path(int(audit["tier"])), audit)
    return audit


engine.validate_final = validate_final


def expected_config(tiers: dict[int, list[dict[str, Any]]]) -> dict[str, Any]:
    gate_proof = verify_positive_gate()
    return {
        "schema": "bf16-reference-official-jfbench-config-v1",
        "run_directory": str(ROOT),
        "runner_script": str(Path(__file__).resolve()),
        "runner_script_sha256": sha_file(Path(__file__).resolve()),
        "output_directory": str(engine.OUTPUT_DIR),
        "tiers": list(TIERS),
        "rows_per_tier": {str(tier): len(tiers[tier]) for tier in TIERS},
        "contract_path": str(ROOT / "CONFIG_CONTRACT.json"),
        "contract_sha256": sha_file(ROOT / "CONFIG_CONTRACT.json"),
        "positive_gate": gate_proof,
        "generation": static_contract()["generation"],
        "deployment": static_contract()["deployment"],
        "judge": static_contract()["judge"],
        "bound_implementation": static_contract()["bound_implementation"],
    }


engine.expected_config = expected_config


def local_validate() -> dict[str, Any]:
    if sha_file(ENGINE_PATH) != ENGINE_SHA256 or sha_file(GATE_PATH) != GATE_SHA256:
        raise FullEvalError("hash-bound source validation failed")
    if sha_file(SERVE_PATH) != SERVE_SHA256:
        raise FullEvalError("serve.py hash changed")
    contract_path = ROOT / "CONFIG_CONTRACT.json"
    if json.loads(contract_path.read_text(encoding="utf-8")) != static_contract():
        raise FullEvalError("CONFIG_CONTRACT.json differs from executable contract")
    tiers = engine.load_frozen_rows()
    if {tier: len(rows) for tier, rows in tiers.items()} != {
        tier: ROWS_PER_TIER for tier in TIERS
    }:
        raise FullEvalError("frozen tier cardinality changed")
    tok, _tok_info = gate.base.load_tokenizer()
    self_tests = gate.run_self_tests_v2(tok)
    sample = payload_for(tiers[1][0])
    if sample.get("stream") is not False or "seed" in sample or "input_ids" in sample:
        raise FullEvalError("sample request violates messages-only/no-seed contract")
    return {
        "status": "pass-offline-sockets-denied",
        "runner_sha256": sha_file(Path(__file__).resolve()),
        "engine_sha256": sha_file(ENGINE_PATH),
        "gate_runner_sha256": sha_file(GATE_PATH),
        "serve_sha256": sha_file(SERVE_PATH),
        "contract_sha256": sha_file(contract_path),
        "frozen_sha256": sha_file(FROZEN_PATH),
        "tier_counts": {str(tier): len(tiers[tier]) for tier in TIERS},
        "request_has_seed": "seed" in sample,
        "request_has_input_ids": "input_ids" in sample,
        "request_stream": sample["stream"],
        "max_concurrency": 1,
        "max_transport_attempts": MAX_ATTEMPTS,
        "evidence_self_tests": self_tests,
        "network_calls": 0,
    }


@contextlib.contextmanager
def sockets_forbidden() -> Any:
    original = socket.socket

    def denied(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("offline validation attempted to open a socket")

    socket.socket = denied  # type: ignore[assignment]
    try:
        yield
    finally:
        socket.socket = original  # type: ignore[assignment]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--validate-local",
        action="store_true",
        help="run hash/dataset/request/evidence tests with sockets denied",
    )
    args = parser.parse_args()
    if args.validate_local:
        with sockets_forbidden():
            print(json.dumps(local_validate(), ensure_ascii=False, sort_keys=True, indent=2))
        return 0
    # The first live action is a local verification of the positive reviewed gate.
    verify_positive_gate()
    return asyncio.run(engine.async_main())


if __name__ == "__main__":
    raise SystemExit(main())
