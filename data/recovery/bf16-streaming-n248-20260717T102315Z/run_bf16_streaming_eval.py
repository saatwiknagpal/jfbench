#!/usr/bin/env python3
from __future__ import annotations

import asyncio
from collections import Counter
from datetime import datetime
from datetime import timezone
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
from typing import Any
from typing import cast
import urllib.request

import aiohttp
import zstandard as zstd

from jfbench.benchmark import eval as jf_eval
import jfbench.llm as jf_llm
from jfbench.llm import LLMClient


RUN_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = Path(
    "/home/ec2-user/code/namazu_quality/jfbench/data/benchmark_results/"
    "namazu-bf16-b300-frozen-v3-seed42-recovered"
)
FROZEN_DIR = Path(
    "/home/ec2-user/code/namazu_quality/jfbench/data/jfbench_frozen_v3_seed42"
)
FROZEN_PATH = FROZEN_DIR / "test.jsonl.zst"
TIERS = (2, 4, 8)
OLD_RUNNER_PIDS = (2517717, 2517719, 2517784)

FROZEN_SHA256 = "fa28dca73559e5920774c51b448cb2313456e35890a43e4b243c869ce877967b"
N1_ARTIFACT = OUTPUT_DIR / "ifbench-test-1-Namazu-BF16-recovered-frozen-v3.jsonl"
N1_ARTIFACT_SHA256 = "cda86e5b3d4bdb55d76d3ae0d8de6cab647786134443736bc0a8dbaabc4f56d7"
N1_MANIFEST = OUTPUT_DIR / "SHA256SUMS"
N1_MANIFEST_SHA256 = "366b38268153c04895f396d51e94665f9adfc16b02c2cbfcd211fda9229833d6"

BASE_URL = (
    "https://modal-labs-cust-sakana--namazu-bf16-8xb300-jfbench-server."
    "us-west.modal.direct"
)
TARGET_API_BASE = f"{BASE_URL}/v1"
MODEL = "SakanaAI/Namazu-BF16"
MODEL_SHORT = "Namazu-BF16-recovered-frozen-v3"
JUDGE_BASE_URL = (
    "https://modal-labs-saatwik-dev--ep-gpt-oss-120b-server."
    "us-west.modal.direct/v1"
)
JUDGE_MODEL = "openai/gpt-oss-120b"
JUDGE_CONFIG = jf_eval.ModelConfig(
    provider="vllm",
    model=JUDGE_MODEL,
    model_short="gpt-oss-120b-modal-medium",
    extra_body={
        "base_url": JUDGE_BASE_URL,
        "api_key": "unused",
        "timeout": 1200,
        "reasoning_effort": "medium",
    },
)
TARGET_CONFIG = jf_eval.ModelConfig(
    provider="vllm",
    model=MODEL,
    model_short=MODEL_SHORT,
    extra_body={
        "base_url": TARGET_API_BASE,
        "api_key": "unused",
        "timeout": 10800,
        "temperature": 0.6,
        "top_p": 0.95,
        "max_tokens": 32000,
        "chat_template_kwargs": {"thinking": True},
    },
)
REQUEST_PARAMETERS: dict[str, Any] = {
    "temperature": 0.6,
    "top_p": 0.95,
    "max_tokens": 32000,
    "n": 1,
    "chat_template_kwargs": {"thinking": True},
    "stream": True,
    "stream_options": {"include_usage": True},
}
# The two final n=4 recovery requests were serialized to minimize their
# exposure to another preemption.  That tier is now final and independently
# audited.  Restore the original transport concurrency for the entirely
# unselected n=8 tier; request and sampling identity remain byte-for-byte
# unchanged.  The content-blind zero-selection transition is pinned below.
MAX_CONCURRENCY = 8
N8_CONCURRENCY_TRANSITION_PATH = RUN_DIR / "N8_CONCURRENCY_TRANSITION.json"
N8_CONCURRENCY_TRANSITION_SHA256 = (
    "1d44822fc286f792670ed63506a77ebafa7534ec42d2e6bc235679da7558b55c"
)
N8_CONCURRENCY_RELAUNCH_PATH = (
    RUN_DIR / "N8_CONCURRENCY_TRANSITION-UNIT_RELAUNCH.json"
)
N8_CONCURRENCY_RELAUNCH_SHA256 = (
    "61996e63fd13816ba92781db00e8f71da78b2b590c38a85352a04738ac963c35"
)
# Keep the original retry budget for every prompt except the two audited
# transport-only recoveries below.  Each immutable sidecar records the exact
# failed-delivery evidence and permits only attempt 4 for its scoped prompt; no
# model, sampling, selection, or retry policy for any other prompt is changed.
DEFAULT_MAX_ATTEMPTS = 3
ATTEMPT_LIMIT_OVERRIDES: dict[tuple[int, int], int] = {(4, 100): 4, (4, 155): 4}
ORIGINAL_CONFIG_SHA256 = "f52868e343d2cca61808b645490185383b0de31c3e8603f8706510210ea91b65"
RECOVERY_EXCEPTION_SPECS: tuple[dict[str, Any], ...] = (
    {
        "path": RUN_DIR / "RECOVERY_EXCEPTION-n4-index100.json",
        "sha256": "b94a8dc28f455104208a04523d4c2f29af1a5ae185113069623556d8eaefbbdb",
        "scope": {"tier": 4, "prompt_index": 100},
        "original_policy": {"default_max_attempts": 3, "overrides": []},
        "current_policy": {
            "default_max_attempts": 3,
            "overrides": [
                {"tier": 4, "prompt_index": 100, "max_attempts": 4},
            ],
        },
    },
    {
        "path": RUN_DIR / "RECOVERY_EXCEPTION-n4-index155.json",
        "sha256": "da88f0014574421fc1bd486370faa6f1285463e5058998094974c63379fc0d1c",
        "scope": {"tier": 4, "prompt_index": 155},
        "original_policy": {
            "default_max_attempts": 3,
            "overrides": [
                {"tier": 4, "prompt_index": 100, "max_attempts": 4},
            ],
        },
        "current_policy": {
            "default_max_attempts": 3,
            "overrides": [
                {"tier": 4, "prompt_index": 100, "max_attempts": 4},
                {"tier": 4, "prompt_index": 155, "max_attempts": 4},
            ],
        },
    },
)
PINNED_INTERRUPTED_STARTED_ATTEMPTS: dict[tuple[int, int, int], str] = {
    (4, 163, 1): "a86053fa8597675aa72d9df6e4a40c0710d17824ad59a2b684f1bd071d1e902c",
}

STATE_PATH = RUN_DIR / "STATE.json"
CONFIG_PATH = RUN_DIR / "CONFIG.json"
PID_PATH = RUN_DIR / "RUNNER_PID.json"
LOCK_PATH = RUN_DIR / "runner.lock"

STATE: dict[str, Any] = {}
ACTIVE_INDICES: set[int] = set()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def embedded_atomic_json_sha256(record_key: str, value: Any) -> str:
    """Reconstruct atomic JSON bytes after jq preserved values but normalized 0.0 to 0."""
    restored = json.loads(json.dumps(value, ensure_ascii=False))
    if record_key == "config":
        metrics = restored["old_runner_absence_proof"]["metrics"]
        for key in metrics:
            metrics[key] = float(metrics[key])
    elif record_key == "state":
        for check in restored.get("exclusive_endpoint_checks", []):
            metrics = check["metrics"]
            for key in metrics:
                metrics[key] = float(metrics[key])
    payload = json.dumps(
        restored, ensure_ascii=False, indent=2, sort_keys=True
    ) + "\n"
    return sha256_text(payload)


def attempt_limit(tier: int, index: int) -> int:
    return ATTEMPT_LIMIT_OVERRIDES.get((tier, index), DEFAULT_MAX_ATTEMPTS)


def current_attempt_policy() -> dict[str, Any]:
    return {
        "default_max_attempts": DEFAULT_MAX_ATTEMPTS,
        "overrides": [
            {
                "tier": tier,
                "prompt_index": index,
                "max_attempts": limit,
            }
            for (tier, index), limit in sorted(ATTEMPT_LIMIT_OVERRIDES.items())
        ],
    }


def n8_concurrency_transition_reference() -> dict[str, Any]:
    path = N8_CONCURRENCY_TRANSITION_PATH
    if not path.is_file() or file_sha256(path) != N8_CONCURRENCY_TRANSITION_SHA256:
        raise RuntimeError(f"n=8 concurrency transition sidecar mismatch: {path}")
    sidecar = json.loads(path.read_text(encoding="utf-8"))
    if sidecar.get("schema") != "bf16-n8-concurrency-transition-v1":
        raise RuntimeError("n=8 concurrency transition schema mismatch")
    if sidecar.get("scope") != {
        "tier": 8,
        "selected_responses_before_transition": 0,
        "active_prompt_index": 0,
        "active_attempt_number": 1,
    }:
        raise RuntimeError("n=8 concurrency transition scope mismatch")
    change = sidecar.get("authorized_source_change", {})
    if change.get("only_runtime_constant") != "MAX_CONCURRENCY":
        raise RuntimeError("n=8 concurrency transition source scope mismatch")
    if change.get("from") != 1 or change.get("to") != MAX_CONCURRENCY:
        raise RuntimeError("n=8 concurrency transition value mismatch")
    if any(change.get(key) != {} for key in (
        "request_payload_changes",
        "sampling_changes",
        "judge_changes",
        "retry_limit_changes",
        "selection_rule_changes",
    )):
        raise RuntimeError("n=8 concurrency transition changes benchmark identity")
    pre = sidecar.get("pre_transition", {})
    embedded_records = {
        "config": "config_sha256",
        "state": "state_sha256",
        "runner_pid": "runner_pid_sha256",
        "index_000_attempt_1": "index_000_attempt_1_sha256",
    }
    for record_key, digest_key in embedded_records.items():
        if embedded_atomic_json_sha256(record_key, pre.get(record_key)) != pre.get(
            digest_key
        ):
            raise RuntimeError(f"n=8 embedded transition record mismatch: {record_key}")
    if pre.get("runner_script_sha256") != (
        "8c65c5aaefbfeaeed0077c0c92034d4cc2002d4c0d045525189d07ac44fc4e4f"
    ):
        raise RuntimeError("n=8 pre-transition runner SHA mismatch")
    return {
        "path": str(path),
        "sha256": N8_CONCURRENCY_TRANSITION_SHA256,
        "scope": sidecar["scope"],
        "from_max_concurrency": 1,
        "to_max_concurrency": MAX_CONCURRENCY,
        "pre_transition_runner_script_sha256": pre["runner_script_sha256"],
    }


def n8_concurrency_transition_references() -> list[dict[str, Any]]:
    original = n8_concurrency_transition_reference()
    path = N8_CONCURRENCY_RELAUNCH_PATH
    if not path.is_file() or file_sha256(path) != N8_CONCURRENCY_RELAUNCH_SHA256:
        raise RuntimeError(f"n=8 concurrency relaunch sidecar mismatch: {path}")
    sidecar = json.loads(path.read_text(encoding="utf-8"))
    if sidecar.get("schema") != "bf16-n8-concurrency-transition-relaunch-v1":
        raise RuntimeError("n=8 concurrency relaunch schema mismatch")
    if sidecar.get("supersedes_restart_expectation_in", {}).get("sha256") != (
        N8_CONCURRENCY_TRANSITION_SHA256
    ):
        raise RuntimeError("n=8 relaunch does not reference the original transition")
    event = sidecar.get("event", {})
    if (
        event.get("process_runner_script_sha256")
        != original["pre_transition_runner_script_sha256"]
        or event.get("selected_responses_before_stop") != 0
        or event.get("active_prompt_index") != 0
        or event.get("active_attempt_number") != 2
        or event.get("partial_content_or_score_was_inspected") is not False
        or event.get("successfully_delivered_response_existed") is not False
    ):
        raise RuntimeError("n=8 old-unit relaunch event mismatch")
    pre = sidecar.get("pre_second_shutdown", {})
    embedded_records = {
        "config": "config_sha256",
        "state": "state_sha256",
        "runner_pid": "runner_pid_sha256",
        "index_000_attempt_1": "index_000_attempt_1_sha256",
        "index_000_attempt_2": "index_000_attempt_2_sha256",
    }
    for record_key, digest_key in embedded_records.items():
        if embedded_atomic_json_sha256(record_key, pre.get(record_key)) != pre.get(
            digest_key
        ):
            raise RuntimeError(f"n=8 embedded relaunch record mismatch: {record_key}")
    final_restart = sidecar.get("authorized_final_restart", {})
    if (
        final_restart.get("max_concurrency") != MAX_CONCURRENCY
        or final_restart.get("index_000_next_attempt") != 3
        or final_restart.get("selected_responses_before_final_restart") != 0
        or final_restart.get("default_max_attempts_unchanged")
        != DEFAULT_MAX_ATTEMPTS
        or final_restart.get("retry_override_added") is not False
    ):
        raise RuntimeError("n=8 final restart authorization mismatch")
    if any(final_restart.get(key) != {} for key in (
        "request_payload_changes",
        "sampling_changes",
        "judge_changes",
        "selection_rule_changes",
    )):
        raise RuntimeError("n=8 relaunch changes benchmark identity")
    return [
        original,
        {
            "path": str(path),
            "sha256": N8_CONCURRENCY_RELAUNCH_SHA256,
            "scope": {
                "tier": 8,
                "selected_responses_before_final_restart": 0,
                "active_prompt_index": 0,
                "active_attempt_number": 2,
            },
            "to_max_concurrency": MAX_CONCURRENCY,
            "next_attempt": 3,
        },
    ]


def recovery_exception_references() -> list[dict[str, Any]]:
    references: list[dict[str, Any]] = []
    for spec in RECOVERY_EXCEPTION_SPECS:
        path = cast("Path", spec["path"])
        scope = cast("dict[str, int]", spec["scope"])
        if not path.is_file():
            raise RuntimeError(f"Recovery exception sidecar missing: {path}")
        sidecar_sha256 = file_sha256(path)
        if sidecar_sha256 != spec["sha256"]:
            raise RuntimeError(f"Recovery exception sidecar SHA mismatch: {path}")
        sidecar = json.loads(path.read_text(encoding="utf-8"))
        if sidecar.get("schema") != "bf16-transport-recovery-exception-v1":
            raise RuntimeError(f"Recovery exception sidecar schema mismatch: {path}")
        if sidecar.get("scope") != scope:
            raise RuntimeError(f"Recovery exception sidecar scope mismatch: {path}")
        policy = sidecar.get("attempt_policy", {})
        if policy.get("original") != spec["original_policy"]:
            raise RuntimeError(f"Recovery exception original policy mismatch: {path}")
        if policy.get("current") != spec["current_policy"]:
            raise RuntimeError(f"Recovery exception current policy mismatch: {path}")
        if policy.get("authorized_additional_attempt_numbers") != [4]:
            raise RuntimeError(f"Recovery exception authorization mismatch: {path}")
        if sidecar.get("original_config", {}).get("file_sha256") != ORIGINAL_CONFIG_SHA256:
            raise RuntimeError(f"Recovery exception original CONFIG SHA mismatch: {path}")
        interrupted = sidecar.get("concurrent_interrupted_attempt")
        if interrupted is not None:
            interrupted_scope = interrupted.get("scope", {})
            key = (
                int(interrupted_scope.get("tier", -1)),
                int(interrupted_scope.get("prompt_index", -1)),
                int(interrupted_scope.get("attempt_number", -1)),
            )
            pinned_sha256 = PINNED_INTERRUPTED_STARTED_ATTEMPTS.get(key)
            interrupted_path = RUN_DIR / str(interrupted.get("path", ""))
            if pinned_sha256 is None or interrupted.get("file_sha256") != pinned_sha256:
                raise RuntimeError(f"Interrupted attempt pin mismatch: {path}")
            if not interrupted_path.is_file() or file_sha256(interrupted_path) != pinned_sha256:
                raise RuntimeError(f"Interrupted attempt bytes changed: {interrupted_path}")
            interrupted_record = json.loads(interrupted_path.read_text(encoding="utf-8"))
            if (
                interrupted_record.get("status") != "started"
                or int(interrupted_record.get("attempt_number", -1)) != key[2]
                or interrupted_record.get("prompt_sha256") != interrupted.get("prompt_sha256")
                or interrupted_record.get("started_at_utc") != interrupted.get("started_at_utc")
            ):
                raise RuntimeError(f"Interrupted attempt record mismatch: {interrupted_path}")
            if interrupted.get("retry_override_added") is not False:
                raise RuntimeError(
                    f"Interrupted attempt unexpectedly changes retry policy: {path}"
                )
        references.append(
            {
                "path": str(path),
                "sha256": sidecar_sha256,
                "scope": scope,
            }
        )
    if current_attempt_policy() != RECOVERY_EXCEPTION_SPECS[-1]["current_policy"]:
        raise RuntimeError("Runner attempt policy does not match recovery exception chain")
    return references


def recovery_exception_reference() -> dict[str, Any]:
    """Retain the original index-100 provenance field for compatibility."""
    return recovery_exception_references()[0]


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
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
    atomic_write_bytes(
        path,
        (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
            "utf-8"
        ),
    )


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    payload = "".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows
    )
    atomic_write_bytes(path, payload.encode("utf-8"))


def set_state(**values: Any) -> None:
    STATE.update(values)
    STATE["updated_at_utc"] = utc_now()
    STATE["active_indices"] = sorted(ACTIVE_INDICES)
    atomic_write_json(STATE_PATH, STATE)


def assert_n1_immutable() -> None:
    if not N1_ARTIFACT.is_file() or file_sha256(N1_ARTIFACT) != N1_ARTIFACT_SHA256:
        raise RuntimeError("Immutable recovered n=1 artifact changed or disappeared")
    if not N1_MANIFEST.is_file() or file_sha256(N1_MANIFEST) != N1_MANIFEST_SHA256:
        raise RuntimeError("Immutable recovered n=1 manifest changed or disappeared")


def load_frozen_rows() -> dict[int, list[dict[str, Any]]]:
    if file_sha256(FROZEN_PATH) != FROZEN_SHA256:
        raise RuntimeError("Frozen dataset SHA mismatch")
    rows: list[dict[str, Any]] = []
    with FROZEN_PATH.open("rb") as raw:
        with zstd.ZstdDecompressor().stream_reader(raw) as reader:
            with io.TextIOWrapper(reader, encoding="utf-8") as text:
                for line in text:
                    if line.strip():
                        value = json.loads(line)
                        if not isinstance(value, dict):
                            raise TypeError("Frozen row is not an object")
                        rows.append(value)
    tiers: dict[int, list[dict[str, Any]]] = {}
    for tier in TIERS:
        filtered = [
            row
            for row in rows
            if row.get("prompt_source") == "ifbench"
            and isinstance(row.get("constraints"), list)
            and len(row["constraints"]) == tier
        ]
        if len(filtered) != 200:
            raise RuntimeError(f"Frozen tier n={tier} contains {len(filtered)} rows, expected 200")
        for row in filtered:
            if len(row.get("constraint_types") or []) != tier:
                raise RuntimeError(f"Frozen constraint type count mismatch in n={tier}")
            if row.get("constraint_set") != "test":
                raise RuntimeError(f"Frozen constraint_set mismatch in n={tier}")
        tiers[tier] = filtered
    return tiers


def read_url_json(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=30) as response:
        if response.status != 200:
            raise RuntimeError(f"GET {url} returned HTTP {response.status}")
        value = json.load(response)
    if not isinstance(value, dict):
        raise TypeError(f"GET {url} did not return an object")
    return value


def target_metrics() -> dict[str, float]:
    with urllib.request.urlopen(f"{BASE_URL}/metrics", timeout=30) as response:
        if response.status != 200:
            raise RuntimeError(f"metrics returned HTTP {response.status}")
        text = response.read().decode("utf-8")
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
    required = {"num_running_reqs_tp0", "num_queue_reqs_tp0"}
    if not required <= values.keys():
        raise RuntimeError(f"Target metrics missing required values: {values}")
    # SGLang creates the endpoint-labelled HTTP gauge lazily.  A fresh server
    # therefore omits this series until its first chat request; the scheduler
    # running/queue gauges above are present from startup and remain required.
    values.setdefault("http_chat_requests_active", 0.0)
    return values


def old_native_runner_processes() -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    own_pid = os.getpid()
    proc = Path("/proc")
    for candidate in proc.iterdir():
        if not candidate.name.isdigit():
            continue
        pid = int(candidate.name)
        if pid == own_pid:
            continue
        try:
            raw = (candidate / "cmdline").read_bytes()
            args = [part.decode("utf-8", errors="replace") for part in raw.split(b"\0") if part]
            cwd = str((candidate / "cwd").resolve())
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        known_pid = pid in OLD_RUNNER_PIDS
        native_stdin_runner = (
            any("jfbench/.venv/bin/python" in arg for arg in args[:1])
            and "-u" in args
            and "-" in args
            and cwd.startswith("/home/ec2-user/code/namazu_quality/jfbench")
        )
        if known_pid or native_stdin_runner:
            found.append({"pid": pid, "args": args, "cwd": cwd, "known_pid": known_pid})
    return found


def endpoint_preflight() -> dict[str, Any]:
    old = old_native_runner_processes()
    if old:
        raise RuntimeError(f"Old/native JFBench runner still exists: {old}")
    models = read_url_json(f"{BASE_URL}/v1/models")
    served = [item.get("id") for item in models.get("data", []) if isinstance(item, dict)]
    if served != [MODEL]:
        raise RuntimeError(f"Endpoint model mismatch: {served}")
    metrics = target_metrics()
    if metrics["num_running_reqs_tp0"] != 0 or metrics["num_queue_reqs_tp0"] != 0:
        raise RuntimeError(f"Endpoint not exclusive/idle before generation: {metrics}")
    return {
        "checked_at_utc": utc_now(),
        "old_runner_pids_checked": list(OLD_RUNNER_PIDS),
        "old_or_native_runners_found": old,
        "served_model_ids": served,
        "metrics": metrics,
    }


def tier_dir(tier: int) -> Path:
    return RUN_DIR / f"tier-{tier}"


def artifact_path(tier: int) -> Path:
    return OUTPUT_DIR / f"ifbench-test-{tier}-{MODEL_SHORT}.jsonl"


def provenance_path(tier: int) -> Path:
    return OUTPUT_DIR / f"RECOVERY_PROVENANCE-n{tier}.json"


def audit_path(tier: int) -> Path:
    return OUTPUT_DIR / f"EVALUATION_AUDIT-n{tier}.json"


def eval_log_path(tier: int) -> Path:
    return OUTPUT_DIR / f"evaluation-n{tier}.log"


def manifest_path(tier: int) -> Path:
    return OUTPUT_DIR / f"SHA256SUMS-n{tier}"


def attempt_path(tier: int, index: int, attempt: int) -> Path:
    return tier_dir(tier) / f"index-{index:03d}-attempt-{attempt}.json"


def selected_path(tier: int, index: int) -> Path:
    return tier_dir(tier) / f"index-{index:03d}-selected.json"


def request_identity() -> dict[str, Any]:
    return {"model": MODEL, **REQUEST_PARAMETERS, "seed": None}


def expected_identity(tier: int, index: int, row: dict[str, Any]) -> dict[str, Any]:
    return {
        "n_constraints": tier,
        "prompt_index": index,
        "data_id": str(row.get("data_id") or row.get("prompt_id") or ""),
        "prompt_sha256": sha256_text(str(row.get("prompt") or "")),
    }


def load_attempts(tier: int, index: int, expected: dict[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(tier_dir(tier).glob(f"index-{index:03d}-attempt-*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        for key, value in expected.items():
            if record.get(key) != value:
                raise RuntimeError(f"Attempt identity mismatch: {path} {key}")
        if record.get("request") != request_identity():
            raise RuntimeError(f"Attempt request config mismatch: {path}")
        number = int(record.get("attempt_number", -1))
        if path != attempt_path(tier, index, number):
            raise RuntimeError(f"Attempt filename/number mismatch: {path}")
        records.append(record)
    numbers = [int(record["attempt_number"]) for record in records]
    if numbers != list(range(1, len(numbers) + 1)):
        raise RuntimeError(f"Non-contiguous attempt history for n={tier} index={index}: {numbers}")
    return records


def make_selected(tier: int, successful: dict[str, Any]) -> dict[str, Any]:
    index = int(successful["prompt_index"])
    attempt_number = int(successful["attempt_number"])
    source_path = attempt_path(tier, index, attempt_number)
    return {
        "schema": "bf16-streaming-selected-v1",
        "selection_rule": "first successfully delivered response; no content or score inspection",
        "n_constraints": tier,
        "prompt_index": index,
        "data_id": successful["data_id"],
        "prompt_sha256": successful["prompt_sha256"],
        "selected_attempt_number": attempt_number,
        "attempt_path": str(source_path.relative_to(RUN_DIR)),
        "attempt_file_sha256": file_sha256(source_path),
        "response": successful["jfbench_response"],
        "response_sha256": successful["jfbench_response_sha256"],
        "raw_content_sha256": successful["content_sha256"],
        "reasoning_content": successful["reasoning_content"],
        "reasoning_content_sha256": successful["reasoning_content_sha256"],
        "finish_reason": successful["finish_reason"],
        "usage": successful["usage"],
        "http_status": successful["http_status"],
        "elapsed_seconds": successful["elapsed_seconds"],
        "response_metadata": successful["response_metadata"],
        "selected_at_utc": utc_now(),
    }


def validate_selected(
    tier: int, index: int, row: dict[str, Any], *, repair_started: bool
) -> dict[str, Any] | None:
    expected = expected_identity(tier, index, row)
    attempts = load_attempts(tier, index, expected)
    successes = [record for record in attempts if record.get("successfully_delivered") is True]
    earliest_success = successes[0] if successes else None
    path = selected_path(tier, index)
    if path.exists():
        selected = json.loads(path.read_text(encoding="utf-8"))
        for key, value in expected.items():
            if selected.get(key) != value:
                raise RuntimeError(f"Selected identity mismatch: {path} {key}")
        if earliest_success is None:
            raise RuntimeError(f"Selected response lacks a successful attempt: {path}")
        canonical = make_selected(tier, earliest_success)
        stable_keys = set(canonical) - {"selected_at_utc"}
        if any(selected.get(key) != canonical.get(key) for key in stable_keys):
            raise RuntimeError(f"Selected response is not the first successful attempt: {path}")
        source = RUN_DIR / selected["attempt_path"]
        if not source.is_file() or file_sha256(source) != selected["attempt_file_sha256"]:
            raise RuntimeError(f"Selected attempt hash mismatch: {path}")
        if sha256_text(str(selected["response"])) != selected["response_sha256"]:
            raise RuntimeError(f"Selected response hash mismatch: {path}")
        return selected

    if earliest_success is not None:
        selected = make_selected(tier, earliest_success)
        atomic_write_json(path, selected)
        return selected

    if repair_started:
        for record in attempts:
            if record.get("status") == "started":
                number = int(record["attempt_number"])
                pinned_sha256 = PINNED_INTERRUPTED_STARTED_ATTEMPTS.get((tier, index, number))
                if pinned_sha256 is not None:
                    path = attempt_path(tier, index, number)
                    if file_sha256(path) != pinned_sha256:
                        raise RuntimeError(f"Pinned interrupted attempt changed: {path}")
                    continue
                record["status"] = "interrupted_before_resume"
                record["successfully_delivered"] = False
                record["completed_at_utc"] = utc_now()
                record["error"] = {
                    "type": "InterruptedAttempt",
                    "message": "Runner ended before this started attempt was atomically finalized",
                }
                atomic_write_json(
                    attempt_path(tier, index, int(record["attempt_number"])), record
                )
    return None


def prepare_tier_state(tier: int, rows: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    directory = tier_dir(tier)
    directory.mkdir(parents=True, exist_ok=True)
    os.chmod(directory, 0o700)
    selected: dict[int, dict[str, Any]] = {}
    for index, row in enumerate(rows):
        value = validate_selected(tier, index, row, repair_started=True)
        if value is not None:
            selected[index] = value
    # Re-read after repairing interrupted attempts and recovering completed attempts.
    for index, row in enumerate(rows):
        if index not in selected:
            value = validate_selected(tier, index, row, repair_started=False)
            if value is not None:
                selected[index] = value
    return selected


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
    return {str(key).lower(): str(value) for key, value in headers.items() if str(key).lower() in allowed}


async def one_attempt(
    session: aiohttp.ClientSession,
    tier: int,
    index: int,
    row: dict[str, Any],
    attempt_number: int,
) -> dict[str, Any]:
    identity = expected_identity(tier, index, row)
    path = attempt_path(tier, index, attempt_number)
    prompt = str(row.get("prompt") or "")
    base = {
        "schema": "bf16-streaming-attempt-v1",
        **identity,
        "attempt_number": attempt_number,
        "started_at_utc": utc_now(),
        "request": request_identity(),
        "status": "started",
    }
    atomic_write_json(path, base)
    set_state(last_attempt={"tier": tier, "index": index, "attempt": attempt_number, "status": "started"})

    started = time.monotonic()
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    metadata: dict[str, Any] = {}
    event_count = 0
    choice_event_count = 0
    done_received = False
    first_event_seconds: float | None = None
    http_status: int | None = None
    headers: dict[str, str] = {}
    error: dict[str, str] | None = None
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        **REQUEST_PARAMETERS,
    }
    try:
        async with session.post(f"{BASE_URL}/v1/chat/completions", json=payload) as response:
            http_status = response.status
            headers = safe_headers(response.headers)
            if response.status != 200:
                body = await response.text()
                raise RuntimeError(f"HTTP {response.status}: {body[:1000]}")
            buffer = b""
            async for chunk in response.content.iter_any():
                if first_event_seconds is None:
                    first_event_seconds = time.monotonic() - started
                buffer += chunk
                while b"\n" in buffer:
                    raw_line, buffer = buffer.split(b"\n", 1)
                    line = raw_line.decode("utf-8", errors="strict").strip()
                    if not line or line.startswith(":") or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        done_received = True
                        continue
                    event = json.loads(data)
                    if not isinstance(event, dict):
                        raise TypeError("SSE event is not an object")
                    event_count += 1
                    for key in ("id", "created", "model", "system_fingerprint", "object"):
                        if event.get(key) is not None and key not in metadata:
                            metadata[key] = event[key]
                    if isinstance(event.get("usage"), dict):
                        usage = event["usage"]
                    choices = event.get("choices") or []
                    if choices:
                        choice_event_count += 1
                        choice = choices[0]
                        delta = choice.get("delta") or {}
                        if isinstance(delta, dict):
                            content = delta.get("content")
                            if content is not None:
                                content_parts.append(str(content))
                            reasoning = delta.get("reasoning_content")
                            if reasoning is None:
                                reasoning = delta.get("reasoning")
                            if reasoning is not None:
                                reasoning_parts.append(str(reasoning))
                        if choice.get("finish_reason") is not None:
                            finish_reason = str(choice["finish_reason"])
            if buffer.strip():
                raise RuntimeError("SSE stream ended with an unterminated non-empty line")
    except asyncio.CancelledError:
        error = {"type": "CancelledError", "message": "Runner task cancelled"}
        raise
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}

    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    delivered = (
        error is None
        and http_status == 200
        and done_received
        and finish_reason is not None
        and choice_event_count > 0
        and metadata.get("model") == MODEL
    )
    result = {
        **base,
        "completed_at_utc": utc_now(),
        "elapsed_seconds": time.monotonic() - started,
        "first_event_seconds": first_event_seconds,
        "http_status": http_status,
        "response_headers": headers,
        "status": "successfully_delivered" if delivered else "delivery_failed",
        "successfully_delivered": delivered,
        "stream": {
            "done_received": done_received,
            "event_count": event_count,
            "choice_event_count": choice_event_count,
        },
        "response_metadata": metadata,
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
    set_state(
        last_attempt={
            "tier": tier,
            "index": index,
            "attempt": attempt_number,
            "status": result["status"],
            "finish_reason": finish_reason,
        }
    )
    return result


async def generate_index(
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    tier: int,
    index: int,
    row: dict[str, Any],
) -> dict[str, Any]:
    existing = validate_selected(tier, index, row, repair_started=False)
    if existing is not None:
        return existing
    attempts = load_attempts(tier, index, expected_identity(tier, index, row))
    next_attempt = len(attempts) + 1
    max_attempts = attempt_limit(tier, index)
    if next_attempt > max_attempts:
        raise RuntimeError(f"n={tier} index={index} exhausted {max_attempts} attempts")
    async with semaphore:
        ACTIVE_INDICES.add(index)
        set_state(stage="target_generation", current_tier=tier)
        try:
            for number in range(next_attempt, max_attempts + 1):
                result = await one_attempt(session, tier, index, row, number)
                if result["successfully_delivered"]:
                    selected = make_selected(tier, result)
                    atomic_write_json(selected_path(tier, index), selected)
                    STATE["tier_selected_counts"][str(tier)] = (
                        int(STATE["tier_selected_counts"].get(str(tier), 0)) + 1
                    )
                    set_state(
                        last_selected={
                            "tier": tier,
                            "index": index,
                            "attempt": number,
                            "finish_reason": result["finish_reason"],
                        }
                    )
                    return selected
                if number < max_attempts:
                    await asyncio.sleep(1)
            raise RuntimeError(f"n={tier} index={index} failed all {max_attempts} attempts")
        finally:
            ACTIVE_INDICES.discard(index)
            set_state(stage="target_generation", current_tier=tier)


async def generate_tier(tier: int, rows: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    selected = prepare_tier_state(tier, rows)
    STATE["tier_selected_counts"][str(tier)] = len(selected)
    set_state(stage="target_generation", current_tier=tier)
    if len(selected) == 200:
        return selected

    proof = endpoint_preflight()
    STATE["exclusive_endpoint_checks"].append({"tier": tier, **proof})
    set_state(stage="target_generation", current_tier=tier)
    timeout = aiohttp.ClientTimeout(total=10800, connect=120, sock_connect=120, sock_read=900)
    connector = aiohttp.TCPConnector(limit=MAX_CONCURRENCY, limit_per_host=MAX_CONCURRENCY)
    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        tasks = [
            generate_index(session, semaphore, tier, index, row)
            for index, row in enumerate(rows)
            if index not in selected
        ]
        await asyncio.gather(*tasks)
    selected = prepare_tier_state(tier, rows)
    if len(selected) != 200:
        raise RuntimeError(f"n={tier} generation ended with {len(selected)}/200 selected")
    return selected


def frozen_metadata(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "prompt_source": str(row.get("prompt_source") or ""),
        "data_id": str(row.get("data_id") or row.get("prompt_id") or ""),
        "n_constraints": len(row["constraints"]),
        "constraint_types": list(row["constraint_types"]),
        "constraint_groups": list(row["constraint_groups"]),
        "constraint_instructions": list(row["constraint_instructions"]),
        "prompt": str(row.get("prompt") or ""),
        "constraint_set": str(row.get("constraint_set") or "test"),
    }


def completion_details(selected: dict[str, Any]) -> dict[str, Any]:
    metadata = selected.get("response_metadata") or {}
    return {
        "id": metadata.get("id"),
        "object": "chat.completion",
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
        "recovery_metadata": {
            "source": "incremental streaming first-success selection",
            "attempt_path": selected["attempt_path"],
            "attempt_file_sha256": selected["attempt_file_sha256"],
            "selected_attempt_number": selected["selected_attempt_number"],
        },
    }


def load_jfbench_tier(tier: int, raw_rows: list[dict[str, Any]]) -> list[Any]:
    os.environ.setdefault("OPENROUTER_API_KEY", "unused")
    loaded = jf_eval._load_dataset_from_path(
        str(FROZEN_DIR), constraint_set="test", judge_config=JUDGE_CONFIG
    )
    dataset = jf_eval._filter_loaded_dataset(
        loaded,
        benchmark="ifbench",
        n_constraints=tier,
        n_benchmark_data=None,
        seed=42,
    )
    if len(dataset) != 200:
        raise RuntimeError(f"JFBench loaded {len(dataset)} rows for n={tier}, expected 200")
    for index, (raw, benchmark_data) in enumerate(zip(raw_rows, dataset, strict=True)):
        if benchmark_data.meta_data.__dict__ != frozen_metadata(raw):
            raise RuntimeError(f"JFBench/frozen metadata mismatch for n={tier} index={index}")
    return dataset


def verify_tier_manifest(tier: int) -> bool:
    manifest = manifest_path(tier)
    if not manifest.is_file():
        return False
    expected_names = {
        artifact_path(tier).name,
        provenance_path(tier).name,
        audit_path(tier).name,
        eval_log_path(tier).name,
    }
    seen: set[str] = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = OUTPUT_DIR / name
        if not path.is_file() or file_sha256(path) != digest:
            raise RuntimeError(f"n={tier} manifest mismatch: {name}")
        seen.add(name)
    if seen != expected_names:
        raise RuntimeError(f"n={tier} manifest names mismatch: {seen}")
    audit = json.loads(audit_path(tier).read_text(encoding="utf-8"))
    provenance = json.loads(provenance_path(tier).read_text(encoding="utf-8"))
    if audit.get("row_count") != 200 or audit.get("null_result_count") != 0:
        raise RuntimeError(f"n={tier} prior audit is not complete")
    if provenance.get("status") != "evaluated_and_validated":
        raise RuntimeError(f"n={tier} prior provenance is not final")
    return True


def materialize_tier(
    tier: int,
    raw_rows: list[dict[str, Any]],
    dataset: list[Any],
    selected: dict[int, dict[str, Any]],
) -> tuple[list[str], dict[str, Any]]:
    result = artifact_path(tier)
    provenance_file = provenance_path(tier)
    if result.exists() or provenance_file.exists():
        raise RuntimeError(f"n={tier} partial output exists without a verified final manifest")
    rows: list[dict[str, Any]] = []
    exact_responses: list[str] = []
    identities: list[dict[str, Any]] = []
    for index, (raw, benchmark_data) in enumerate(zip(raw_rows, dataset, strict=True)):
        chosen = selected[index]
        expected = expected_identity(tier, index, raw)
        for key, value in expected.items():
            if chosen.get(key) != value:
                raise RuntimeError(f"Selected/frozen mismatch for n={tier} index={index} {key}")
        chosen = validate_selected(tier, index, raw, repair_started=False)
        if chosen is None:
            raise RuntimeError(f"Selected response disappeared for n={tier} index={index}")
        response = str(chosen["response"])
        exact_responses.append(response)
        rows.append(
            {
                "model": MODEL,
                "model_short": MODEL_SHORT,
                "prompt_index": index,
                "response": response,
                "response_details": completion_details(chosen),
                "reasoning_content": str(chosen.get("reasoning_content") or ""),
                "results": None,
                **benchmark_data.meta_data.__dict__,
            }
        )
        identities.append(
            {
                **expected,
                "response_sha256": chosen["response_sha256"],
                "selected_file_sha256": file_sha256(selected_path(tier, index)),
                "attempt_file_sha256": chosen["attempt_file_sha256"],
            }
        )
    atomic_write_jsonl(result, rows)
    identity_payload = json.dumps(
        identities, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    provenance = {
        "schema": "bf16-streaming-tier-provenance-v1",
        "materialized_at_utc": utc_now(),
        "tier": tier,
        "sources": {
            "frozen_path": str(FROZEN_PATH),
            "frozen_sha256": FROZEN_SHA256,
            "run_directory": str(RUN_DIR),
            "runner_script_sha256": file_sha256(Path(__file__)),
            "selected_count": 200,
            "selection_rule": "first successfully delivered response; no content or score inspection",
            "selected_identity_records_sha256": sha256_bytes(identity_payload),
        },
        "output": {
            "result_path": str(result),
            "generation_stage_sha256": file_sha256(result),
            "generation_stage_rows": 200,
            "generation_stage_null_results": 200,
        },
        "generation_config": {
            "endpoint": TARGET_API_BASE,
            "model": MODEL,
            "parameters": REQUEST_PARAMETERS,
            "seed": None,
            "max_concurrency": MAX_CONCURRENCY,
            "max_attempts": DEFAULT_MAX_ATTEMPTS,
            "attempt_policy": current_attempt_policy(),
        },
        "evaluation_plan": {
            "with_generate": False,
            "with_eval": True,
            "override": True,
            "judge_endpoint": JUDGE_BASE_URL,
            "judge_model": JUDGE_MODEL,
            "reasoning_effort": "medium",
            "hard_target_network_guard": True,
        },
        "responses_sha256_null_delimited_utf8": sha256_bytes(
            b"\0".join(value.encode("utf-8") for value in exact_responses)
        ),
        "status": "generation_materialized_evaluation_pending",
    }
    if tier == 4:
        exception_references = recovery_exception_references()
        provenance["sources"]["recovery_exception"] = exception_references[0]
        provenance["sources"]["recovery_exceptions"] = exception_references
    if tier == 8:
        provenance["sources"]["transport_transitions"] = (
            n8_concurrency_transition_references()
        )
    atomic_write_json(provenance_file, provenance)
    return exact_responses, provenance


def load_or_materialize_tier(
    tier: int,
    raw_rows: list[dict[str, Any]],
    dataset: list[Any],
    selected: dict[int, dict[str, Any]],
) -> tuple[list[str], dict[str, Any], bool]:
    """Return exact responses, provenance, and whether evaluation is already present."""
    result = artifact_path(tier)
    provenance_file = provenance_path(tier)
    if not result.exists() and not provenance_file.exists():
        responses, provenance = materialize_tier(tier, raw_rows, dataset, selected)
        return responses, provenance, False
    if result.exists() != provenance_file.exists():
        raise RuntimeError(f"n={tier} has only one of artifact/provenance; refusing recovery")

    provenance = json.loads(provenance_file.read_text(encoding="utf-8"))
    if provenance.get("tier") != tier:
        raise RuntimeError(f"n={tier} provenance tier mismatch")
    if provenance.get("sources", {}).get("frozen_sha256") != FROZEN_SHA256:
        raise RuntimeError(f"n={tier} provenance frozen SHA mismatch")
    if tier == 4:
        exception_references = recovery_exception_references()
        if provenance.get("sources", {}).get("recovery_exception") != exception_references[0]:
            raise RuntimeError("n=4 provenance index-100 recovery exception mismatch")
        if provenance.get("sources", {}).get("recovery_exceptions") != exception_references:
            raise RuntimeError("n=4 provenance recovery exception chain mismatch")
    if tier == 8:
        transition_references = n8_concurrency_transition_references()
        if provenance.get("sources", {}).get("transport_transitions") != transition_references:
            raise RuntimeError("n=8 provenance transport transition mismatch")
    rows = [json.loads(line) for line in result.read_text(encoding="utf-8").splitlines()]
    if len(rows) != 200:
        raise RuntimeError(f"n={tier} resumable artifact has {len(rows)} rows, expected 200")
    exact_responses: list[str] = []
    result_states: list[str] = []
    for index, (row, raw, benchmark_data) in enumerate(zip(rows, raw_rows, dataset, strict=True)):
        chosen = validate_selected(tier, index, raw, repair_started=False)
        if chosen is None:
            raise RuntimeError(f"n={tier} selected response missing during artifact resume at {index}")
        response = str(chosen["response"])
        exact_responses.append(response)
        if row.get("prompt_index") != index:
            raise RuntimeError(f"n={tier} resumable artifact index mismatch at {index}")
        if row.get("model") != MODEL or row.get("model_short") != MODEL_SHORT:
            raise RuntimeError(f"n={tier} resumable artifact model mismatch at {index}")
        if row.get("response") != response:
            raise RuntimeError(f"n={tier} resumable artifact response mismatch at {index}")
        for key, expected in benchmark_data.meta_data.__dict__.items():
            if row.get(key) != expected:
                raise RuntimeError(f"n={tier} resumable metadata mismatch at {index}:{key}")
        result_states.append("null" if row.get("results") is None else "evaluated")
    state_set = set(result_states)
    if state_set == {"null"}:
        expected_hash = provenance.get("output", {}).get("generation_stage_sha256")
        if file_sha256(result) != expected_hash:
            raise RuntimeError(f"n={tier} null generation-stage artifact SHA mismatch")
        if provenance.get("status") != "generation_materialized_evaluation_pending":
            raise RuntimeError(f"n={tier} null artifact has unexpected provenance status")
        return exact_responses, provenance, False
    if state_set == {"evaluated"}:
        network_path = tier_dir(tier) / "judge-network-audit.json"
        if not network_path.is_file():
            raise RuntimeError(
                f"n={tier} evaluated artifact lacks durable judge network audit; refusing to infer"
            )
        return exact_responses, provenance, True
    raise RuntimeError(f"n={tier} artifact has mixed null/evaluated rows; refusing recovery")


class Tee:
    def __init__(self, original: Any, log: Any) -> None:
        self.original = original
        self.log = log

    def write(self, value: str) -> int:
        self.original.write(value)
        self.log.write(value)
        self.log.flush()
        return len(value)

    def flush(self) -> None:
        self.original.flush()
        self.log.flush()

    def isatty(self) -> bool:
        return False


async def judge_only(tier: int, dataset: list[Any]) -> dict[str, Any]:
    network = {
        "judge_logical_async_ask_calls": 0,
        "judge_prompt_count": 0,
        "target_generation_call_attempts": 0,
        "unexpected_llm_call_attempts": 0,
        "observed_endpoints": {},
    }
    original = LLMClient.async_ask

    async def guarded(
        self: LLMClient,
        prompts: list[str],
        *,
        use_tqdm: bool = False,
    ) -> tuple[list[str], list[Any]]:
        endpoint = str(self.base_url or "")
        key = f"{endpoint}|{self.model}"
        network["observed_endpoints"][key] = network["observed_endpoints"].get(key, 0) + 1
        if self.model == MODEL or endpoint.rstrip("/") == TARGET_API_BASE.rstrip("/"):
            network["target_generation_call_attempts"] += 1
            raise RuntimeError("Hard guard blocked forbidden BF16 target call during judge")
        if self.model != JUDGE_MODEL or endpoint.rstrip("/") != JUDGE_BASE_URL.rstrip("/"):
            network["unexpected_llm_call_attempts"] += 1
            raise RuntimeError(f"Hard guard blocked unexpected LLM call: {key}")
        network["judge_logical_async_ask_calls"] += 1
        network["judge_prompt_count"] += len(prompts)
        return await original(self, prompts, use_tqdm=use_tqdm)

    LLMClient.async_ask = guarded
    try:
        returned = await jf_eval.evaluate_model(
            dataset=dataset,
            config=TARGET_CONFIG,
            with_generate=False,
            with_eval=True,
            override=True,
            results_path=artifact_path(tier),
            client=None,
            n_concurrent_generations=-1,
        )
    finally:
        LLMClient.async_ask = original
    network["returned_target_client_is_none"] = returned is None
    if returned is not None or network["target_generation_call_attempts"]:
        raise RuntimeError(f"Target client/call detected during n={tier} judge")
    if network["unexpected_llm_call_attempts"]:
        raise RuntimeError(f"Unexpected LLM call detected during n={tier} judge")
    atomic_write_json(tier_dir(tier) / "judge-network-audit.json", network)
    return network


def validate_final(
    tier: int,
    raw_rows: list[dict[str, Any]],
    dataset: list[Any],
    exact_responses: list[str],
    network: dict[str, Any],
) -> dict[str, Any]:
    result = artifact_path(tier)
    rows = [json.loads(line) for line in result.read_text(encoding="utf-8").splitlines()]
    if len(rows) != 200:
        raise RuntimeError(f"n={tier} final row count {len(rows)} != 200")
    indices = [int(row["prompt_index"]) for row in rows]
    if indices != list(range(200)) or len(set(indices)) != 200:
        raise RuntimeError(f"n={tier} prompt indices are not exact ordered 0..199")
    null_results = 0
    non_boolean = 0
    mapping_errors: list[str] = []
    passed = 0
    individual_true = 0
    empty = 0
    finishes: Counter[str] = Counter()
    for index, (row, raw, benchmark_data, response) in enumerate(
        zip(rows, raw_rows, dataset, exact_responses, strict=True)
    ):
        if row.get("model") != MODEL or row.get("model_short") != MODEL_SHORT:
            mapping_errors.append(f"{index}:model")
        for key, expected in benchmark_data.meta_data.__dict__.items():
            if row.get(key) != expected:
                mapping_errors.append(f"{index}:{key}")
        if row.get("response") != response:
            mapping_errors.append(f"{index}:response")
        results = row.get("results")
        if results is None:
            null_results += 1
            continue
        if not isinstance(results, dict) or len(results) != tier:
            non_boolean += 1
            continue
        if set(results) != set(raw["constraint_types"]):
            mapping_errors.append(f"{index}:result_keys")
        values = list(results.values())
        if any(type(value) is not bool for value in values):
            non_boolean += 1
            continue
        passed += int(all(values))
        individual_true += sum(1 for value in values if value)
        empty += int(not str(row.get("response") or "").strip())
        details = row.get("response_details")
        if not isinstance(details, dict) or not (details.get("choices") or []):
            mapping_errors.append(f"{index}:response_details")
        else:
            finish = details["choices"][0].get("finish_reason")
            finishes[str(finish) if finish is not None else "unknown"] += 1
    if mapping_errors or null_results or non_boolean:
        raise RuntimeError(
            f"n={tier} validation failed mapping={mapping_errors[:20]} "
            f"null={null_results} non_boolean={non_boolean}"
        )
    if sum(finishes.values()) != 200 or "unknown" in finishes:
        raise RuntimeError(f"n={tier} incomplete finish diagnostics: {dict(finishes)}")
    log_text = eval_log_path(tier).read_text(encoding="utf-8")
    audit = {
        "schema": "bf16-streaming-tier-audit-v1",
        "validated_at_utc": utc_now(),
        "tier": tier,
        "result_path": str(result),
        "result_sha256": file_sha256(result),
        "row_count": 200,
        "unique_prompt_indices": 200,
        "prompt_index_range": [0, 199],
        "exact_frozen_metadata_mappings": 200,
        "exact_selected_responses": 200,
        "mapping_error_count": 0,
        "null_result_count": 0,
        "non_boolean_result_count": 0,
        "passed": passed,
        "failed": 200 - passed,
        "score": passed / 200,
        "score_percent": 100.0 * passed / 200,
        "individual_constraints_true": individual_true,
        "individual_constraints_total": 200 * tier,
        "individual_score": individual_true / (200 * tier),
        "empty_final_count": empty,
        "finish_reasons": dict(finishes),
        "evaluation_exception_log_count": log_text.count("Evaluation fails for ID"),
        "judge_retry_warning_log_count": log_text.count("Error querying vllm for prompt"),
        "network_audit": network,
    }
    if audit["evaluation_exception_log_count"]:
        raise RuntimeError(f"n={tier} JFBench evaluation exceptions logged")
    atomic_write_json(audit_path(tier), audit)
    return audit


def finalize_tier(tier: int, provenance: dict[str, Any], audit: dict[str, Any]) -> None:
    assert_n1_immutable()
    provenance["evaluated_at_utc"] = utc_now()
    provenance["output"]["final_sha256"] = audit["result_sha256"]
    provenance["output"]["final_rows"] = 200
    provenance["evaluation_result"] = {
        "passed": audit["passed"],
        "failed": audit["failed"],
        "score": audit["score"],
        "individual_constraints_true": audit["individual_constraints_true"],
        "individual_constraints_total": audit["individual_constraints_total"],
        "target_generation_call_attempts_during_judge": audit["network_audit"][
            "target_generation_call_attempts"
        ],
        "judge_logical_async_ask_calls": audit["network_audit"][
            "judge_logical_async_ask_calls"
        ],
    }
    provenance["status"] = "evaluated_and_validated"
    atomic_write_json(provenance_path(tier), provenance)
    paths = [artifact_path(tier), provenance_path(tier), audit_path(tier), eval_log_path(tier)]
    lines: list[str] = []
    for path in sorted(paths, key=lambda item: item.name):
        os.chmod(path, 0o600)
        lines.append(f"{file_sha256(path)}  {path.name}")
    atomic_write_bytes(manifest_path(tier), ("\n".join(lines) + "\n").encode("utf-8"))
    if not verify_tier_manifest(tier):
        raise RuntimeError(f"n={tier} final manifest verification did not pass")
    assert_n1_immutable()


async def evaluate_tier(
    tier: int,
    raw_rows: list[dict[str, Any]],
    selected: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    if verify_tier_manifest(tier):
        return json.loads(audit_path(tier).read_text(encoding="utf-8"))
    dataset = load_jfbench_tier(tier, raw_rows)
    exact_responses, provenance, already_evaluated = load_or_materialize_tier(
        tier, raw_rows, dataset, selected
    )
    set_state(stage="judge_only", current_tier=tier)
    log_path = eval_log_path(tier)
    if already_evaluated:
        if not log_path.is_file():
            raise RuntimeError(f"n={tier} evaluated artifact lacks evaluation log")
        network = json.loads(
            (tier_dir(tier) / "judge-network-audit.json").read_text(encoding="utf-8")
        )
    else:
        fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8", buffering=1) as log:
            old_stdout, old_stderr = sys.stdout, sys.stderr
            sys.stdout, sys.stderr = Tee(old_stdout, log), Tee(old_stderr, log)
            try:
                print(
                    f"JFBench n={tier}: with_generate=false, with_eval=true, override=true; "
                    "hard target network guard active"
                )
                network = await judge_only(tier, dataset)
            finally:
                sys.stdout, sys.stderr = old_stdout, old_stderr
    audit = validate_final(tier, raw_rows, dataset, exact_responses, network)
    finalize_tier(tier, provenance, audit)
    return audit


def acquire_runner_lock() -> int:
    fd = os.open(LOCK_PATH, os.O_WRONLY | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(fd)
        raise RuntimeError("Another BF16 streaming runner already holds the run lock") from exc
    return fd


def write_initial_records(preflight: dict[str, Any], tiers: dict[int, list[dict[str, Any]]]) -> None:
    script = Path(__file__)
    config = {
        "schema": "bf16-streaming-n248-config-v1",
        "created_at_utc": utc_now(),
        "run_directory": str(RUN_DIR),
        "runner_script": str(script),
        "runner_script_sha256": file_sha256(script),
        "output_directory": str(OUTPUT_DIR),
        "tiers": list(TIERS),
        "rows_per_tier": {str(tier): len(tiers[tier]) for tier in TIERS},
        "frozen": {"path": str(FROZEN_PATH), "sha256": FROZEN_SHA256},
        "immutable_n1": {
            "artifact": str(N1_ARTIFACT),
            "artifact_sha256": N1_ARTIFACT_SHA256,
            "manifest": str(N1_MANIFEST),
            "manifest_sha256": N1_MANIFEST_SHA256,
        },
        "generation": {
            "endpoint": TARGET_API_BASE,
            "model": MODEL,
            "model_short": MODEL_SHORT,
            "parameters": REQUEST_PARAMETERS,
            "model_seed": None,
            "transport": "OpenAI-compatible SSE streaming",
            "max_concurrency": MAX_CONCURRENCY,
            "max_attempts": DEFAULT_MAX_ATTEMPTS,
            "attempt_policy": {
                "original": {
                    "config_path": str(CONFIG_PATH),
                    "config_sha256": ORIGINAL_CONFIG_SHA256,
                    "default_max_attempts": DEFAULT_MAX_ATTEMPTS,
                    "overrides": [],
                },
                "current": current_attempt_policy(),
            },
            # Preserve the original singular index-100 field and add the full
            # ordered exception chain for newer recovery scopes.
            "recovery_exception": recovery_exception_reference(),
            "recovery_exceptions": recovery_exception_references(),
            "selection_rule": "first successfully delivered response; no content or score inspection",
            "transport_transitions": n8_concurrency_transition_references(),
        },
        "judge": {
            "endpoint": JUDGE_BASE_URL,
            "model": JUDGE_MODEL,
            "reasoning_effort": "medium",
            "timeout_seconds": 1200,
            "with_generate": False,
            "with_eval": True,
            "override": True,
            "hard_target_network_guard": True,
        },
        "old_runner_absence_proof": preflight,
    }
    atomic_write_json(CONFIG_PATH, config)
    atomic_write_json(
        PID_PATH,
        {
            "pid": os.getpid(),
            "session_id": os.getsid(0),
            "process_group_id": os.getpgrp(),
            "started_at_utc": utc_now(),
            "script_sha256": config["runner_script_sha256"],
        },
    )


async def async_main() -> int:
    global STATE
    os.chmod(RUN_DIR, 0o700)
    lock_fd = acquire_runner_lock()
    _ = lock_fd
    assert_n1_immutable()
    tiers = load_frozen_rows()
    preflight = endpoint_preflight()
    write_initial_records(preflight, tiers)
    existing_counts = {
        str(tier): len(prepare_tier_state(tier, tiers[tier])) for tier in TIERS
    }
    STATE = {
        "schema": "bf16-streaming-n248-state-v1",
        "started_at_utc": utc_now(),
        "status": "active",
        "stage": "initialized",
        "current_tier": None,
        "active_indices": [],
        "tier_selected_counts": existing_counts,
        "tier_results": {},
        "exclusive_endpoint_checks": [{"tier": "initial", **preflight}],
        "last_error": None,
    }
    set_state()
    jf_llm.N_PARALLEL_REQUEST = 200
    try:
        for tier in TIERS:
            assert_n1_immutable()
            set_state(stage="preparing_generation", current_tier=tier)
            selected = await generate_tier(tier, tiers[tier])
            set_state(stage="materialize_and_judge", current_tier=tier)
            audit = await evaluate_tier(tier, tiers[tier], selected)
            STATE["tier_results"][str(tier)] = {
                "passed": audit["passed"],
                "score": audit["score"],
                "individual_constraints_true": audit["individual_constraints_true"],
                "individual_constraints_total": audit["individual_constraints_total"],
                "artifact_sha256": audit["result_sha256"],
                "manifest_sha256": file_sha256(manifest_path(tier)),
            }
            set_state(stage="tier_complete", current_tier=tier)
            print(
                f"TIER_COMPLETE n={tier} passed={audit['passed']}/200 "
                f"score={audit['score_percent']:.3f}% sha256={audit['result_sha256']}",
                flush=True,
            )
        set_state(status="complete", stage="complete", current_tier=None, completed_at_utc=utc_now())
        print("BF16_STREAMING_N248_COMPLETE", flush=True)
        return 0
    except Exception as exc:
        set_state(
            status="failed",
            stage="failed",
            last_error={"type": type(exc).__name__, "message": str(exc)},
            failed_at_utc=utc_now(),
        )
        print(f"BF16_STREAMING_N248_FAILED {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise


def main() -> int:
    return asyncio.run(async_main())


if __name__ == "__main__":
    raise SystemExit(main())
