#!/usr/bin/env python3
"""Resumable frozen JFBench runner for Namazu NVFP4 W4A16 shared gate/up-scale control with DFlash.

Generation is persisted per prompt as immutable start, final-attempt, and
first-success selection records.  Each tier is materialized in frozen order,
judged without generation, validated, and sealed by a SHA256 manifest.
"""
from __future__ import annotations

import asyncio
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
from typing import Any
import urllib.request

import aiohttp
import zstandard as zstd

from jfbench.benchmark import eval as jf_eval
import jfbench.llm as jf_llm
from jfbench.llm import LLMClient


RUN_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = Path(
    "/home/ec2-user/code/namazu_quality/jfbench/data/benchmark_results/"
    "namazu-nvfp4-w4a16-shared-gate-up-scale-dflash-frozen-v3-seed42"
)
FROZEN_DIR = Path(
    "/home/ec2-user/code/namazu_quality/jfbench/data/jfbench_frozen_v3_seed42"
)
FROZEN_PATH = FROZEN_DIR / "test.jsonl.zst"
FROZEN_SHA256 = "fa28dca73559e5920774c51b448cb2313456e35890a43e4b243c869ce877967b"
TIERS = (1, 2, 4, 8)
ROWS_PER_TIER = 200

BASE_URL = (
    "https://modal-labs-cust-sakana--namazu-nvfp4-w4a16-dflash-server."
    "us-west.modal.direct"
)
TARGET_API_BASE = f"{BASE_URL}/v1"
MODEL = "SakanaAI/Namazu-NVFP4-W4A16"
MODEL_SHORT = "Namazu-NVFP4-W4A16-SharedGateUpScale-DFlash-frozen-v3"
SCIENTIFIC_LABEL = (
    "NVFP4 W4A16 shared gate/up-scale control + DFlash — "
    "not independent gate/up scales."
)
SERVE_PATH = Path(
    "/home/ec2-user/code/namazu_quality/autoinference/deployments/"
    "namazu_nvfp4_w4a16_4xb200/serve.py"
)
EXPECTED_SERVE_SHA256 = (
    "a0910e75971c0019655f83c47354b7f08bc2bfef02abb26213aa1e4b10c01e86"
)
EXPECTED_BRANCH_NAME = "kimi-b200-w4a16-dflash-grammar-fp32router"
EXPECTED_BRANCH_COMMIT = "64310d6321e67b1e27b4654f93044134f0d66908"
EXPECTED_MODAL_WORKSPACE = "modal-labs"
EXPECTED_MODAL_ENVIRONMENT = "cust-sakana"
EXPECTED_MODAL_APP_NAME = "namazu-nvfp4-w4a16-dflash"
EXPECTED_GPU_CONFIG: dict[str, Any] = {
    "gpu_type": "B200",
    "gpu_count": 4,
    "tensor_parallel_size": 4,
}
REQUIRED_SERVING_FLAGS: dict[str, str] = {
    "--quantization": "modelopt_fp4",
    "--fp4-gemm-backend": "marlin",
    "--moe-runner-backend": "marlin",
    "--moe-a2a-backend": "none",
    "--kv-cache-dtype": "bfloat16",
}
REQUIRED_DISABLED_ENVIRONMENT = [
    "SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION"
]
JUDGE_BASE_URL = (
    "https://modal-labs-saatwik-dev--ep-gpt-oss-120b-server."
    "us-west.modal.direct/v1"
)
JUDGE_MODEL = "openai/gpt-oss-120b"

REQUEST_PARAMETERS: dict[str, Any] = {
    "temperature": 0.6,
    "top_p": 0.95,
    "max_tokens": 32000,
    "n": 1,
    "chat_template_kwargs": {"thinking": True},
    "stream": True,
    "stream_options": {"include_usage": True},
}
MAX_CONCURRENCY = 8
MAX_ATTEMPTS = 3
TARGET_TIMEOUT_SECONDS = 10800
JUDGE_TIMEOUT_SECONDS = 1200

JUDGE_CONFIG = jf_eval.ModelConfig(
    provider="vllm",
    model=JUDGE_MODEL,
    model_short="gpt-oss-120b-modal-medium",
    extra_body={
        "base_url": JUDGE_BASE_URL,
        "api_key": "unused",
        "timeout": JUDGE_TIMEOUT_SECONDS,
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
        "timeout": TARGET_TIMEOUT_SECONDS,
        "temperature": 0.6,
        "top_p": 0.95,
        "max_tokens": 32000,
        "chat_template_kwargs": {"thinking": True},
    },
)

CONFIG_PATH = RUN_DIR / "CONFIG.json"
STATE_PATH = RUN_DIR / "STATE.json"
PID_PATH = RUN_DIR / "RUNNER_PID.json"
LOCK_PATH = RUN_DIR / "runner.lock"
LAUNCH_DIR = RUN_DIR / "launches"
PREDEPLOY_CONFIG_PATH = RUN_DIR / "PREDEPLOY_CONFIG.json"
DEPLOYMENT_PROVENANCE_PATH = RUN_DIR / "DEPLOYMENT_PROVENANCE.json"
DEPLOYMENT_PROVENANCE_TEMPLATE_PATH = (
    RUN_DIR / "DEPLOYMENT_PROVENANCE.template.json"
)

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


def json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        os.chmod(path, 0o600)
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_create_bytes(path: Path, payload: bytes) -> None:
    """Create a durable immutable record and refuse to replace existing bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        raise


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_bytes(path, json_bytes(value))


def atomic_create_json(path: Path, value: Any) -> None:
    atomic_create_bytes(path, json_bytes(value))


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    payload = "".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
        for row in rows
    ).encode("utf-8")
    atomic_write_bytes(path, payload)


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def expected_deployment_provenance_template() -> dict[str, Any]:
    """Return the intentionally incomplete post-deploy evidence template."""
    return {
        "schema": "w4a16-sharedscale-deployment-provenance-v1",
        "scientific_label": SCIENTIFIC_LABEL,
        "artifact": {
            "modal_workspace": None,
            "modal_environment": None,
            "volume_name": None,
            "checkpoint_path": None,
            "audit_path": None,
            "audit_sha256": None,
            "audit_status": None,
        },
        "source": {
            "serve_path": str(SERVE_PATH),
            "serve_sha256": None,
            "branch_name": EXPECTED_BRANCH_NAME,
            "branch_commit": None,
        },
        "deployment": {
            "modal_workspace": EXPECTED_MODAL_WORKSPACE,
            "modal_environment": EXPECTED_MODAL_ENVIRONMENT,
            "app_name": EXPECTED_MODAL_APP_NAME,
            "app_id": None,
            "deployment_url": None,
            "deployed_at_utc": None,
            "endpoint": TARGET_API_BASE,
            "model": MODEL,
            "gpu": {
                "gpu_type": None,
                "gpu_count": None,
                "tensor_parallel_size": None,
            },
            "serving_flags": REQUIRED_SERVING_FLAGS,
            "disabled_environment_variables": REQUIRED_DISABLED_ENVIRONMENT,
        },
        "smoke": {
            "record_path": None,
            "record_sha256": None,
            "status": None,
            "served_model_ids": None,
        },
    }


def is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
        and value != "0" * 64
    )


def require_value(value: Any, context: str) -> Any:
    if value is None:
        raise RuntimeError(f"Required deployment provenance is unset: {context}")
    if isinstance(value, str) and (
        not value.strip()
        or "PLACEHOLDER" in value.upper()
        or "__REQUIRED__" in value.upper()
        or value.upper().startswith("TODO")
    ):
        raise RuntimeError(
            f"Required deployment provenance is a placeholder: {context}"
        )
    return value


def require_exact_keys(
    value: dict[str, Any], expected: set[str], context: str
) -> None:
    if set(value) != expected:
        raise RuntimeError(
            f"Deployment provenance keys mismatch for {context}: "
            f"actual={sorted(value)} expected={sorted(expected)}"
        )


def validated_evidence_file(path_value: Any, hash_value: Any, context: str) -> Path:
    path = Path(str(require_value(path_value, f"{context}.path")))
    if not path.is_absolute() or not path.is_file():
        raise RuntimeError(
            f"Deployment provenance evidence path is missing/non-absolute: {context}"
        )
    digest = require_value(hash_value, f"{context}.sha256")
    if not is_sha256(digest) or file_sha256(path) != digest:
        raise RuntimeError(f"Deployment provenance evidence hash mismatch: {context}")
    return path


def load_deployment_provenance() -> dict[str, Any]:
    """Validate all deployment evidence before any endpoint/result mutation."""
    if not DEPLOYMENT_PROVENANCE_PATH.is_file():
        raise RuntimeError(
            "DEPLOYMENT_PROVENANCE.json is required before launch; copy the "
            "template and replace every null with independently verified evidence"
        )
    value = read_json(DEPLOYMENT_PROVENANCE_PATH)
    require_exact_keys(
        value,
        {"schema", "scientific_label", "artifact", "source", "deployment", "smoke"},
        "root",
    )
    if value["schema"] != "w4a16-sharedscale-deployment-provenance-v1":
        raise RuntimeError("Deployment provenance schema mismatch")
    if value["scientific_label"] != SCIENTIFIC_LABEL:
        raise RuntimeError("Deployment provenance scientific label mismatch")

    artifact = value["artifact"]
    if not isinstance(artifact, dict):
        raise RuntimeError("Deployment provenance artifact block is not an object")
    require_exact_keys(
        artifact,
        {
            "modal_workspace",
            "modal_environment",
            "volume_name",
            "checkpoint_path",
            "audit_path",
            "audit_sha256",
            "audit_status",
        },
        "artifact",
    )
    if artifact["modal_workspace"] != EXPECTED_MODAL_WORKSPACE:
        raise RuntimeError("Artifact Modal workspace mismatch")
    if artifact["modal_environment"] != EXPECTED_MODAL_ENVIRONMENT:
        raise RuntimeError("Artifact Modal environment mismatch")
    require_value(artifact["volume_name"], "artifact.volume_name")
    checkpoint_path = str(
        require_value(artifact["checkpoint_path"], "artifact.checkpoint_path")
    )
    if not checkpoint_path.startswith("/"):
        raise RuntimeError("Artifact checkpoint_path must be volume-absolute")
    validated_evidence_file(
        artifact["audit_path"], artifact["audit_sha256"], "artifact.audit"
    )
    if artifact["audit_status"] != "pass":
        raise RuntimeError("Artifact audit status is not pass")

    source = value["source"]
    if not isinstance(source, dict):
        raise RuntimeError("Deployment provenance source block is not an object")
    require_exact_keys(
        source,
        {"serve_path", "serve_sha256", "branch_name", "branch_commit"},
        "source",
    )
    if source["serve_path"] != str(SERVE_PATH) or not SERVE_PATH.is_file():
        raise RuntimeError("Deployment provenance serve path mismatch/missing")
    if (
        source["serve_sha256"] != EXPECTED_SERVE_SHA256
        or file_sha256(SERVE_PATH) != EXPECTED_SERVE_SHA256
    ):
        raise RuntimeError("Deployment provenance serve SHA256 mismatch")
    if source["branch_name"] != EXPECTED_BRANCH_NAME:
        raise RuntimeError("Deployment provenance branch name mismatch")
    if source["branch_commit"] != EXPECTED_BRANCH_COMMIT:
        raise RuntimeError("Deployment provenance branch commit mismatch")

    deployment = value["deployment"]
    if not isinstance(deployment, dict):
        raise RuntimeError("Deployment provenance deployment block is not an object")
    require_exact_keys(
        deployment,
        {
            "modal_workspace",
            "modal_environment",
            "app_name",
            "app_id",
            "deployment_url",
            "deployed_at_utc",
            "endpoint",
            "model",
            "gpu",
            "serving_flags",
            "disabled_environment_variables",
        },
        "deployment",
    )
    expected_deployment = {
        "modal_workspace": EXPECTED_MODAL_WORKSPACE,
        "modal_environment": EXPECTED_MODAL_ENVIRONMENT,
        "app_name": EXPECTED_MODAL_APP_NAME,
        "endpoint": TARGET_API_BASE,
        "model": MODEL,
        "gpu": EXPECTED_GPU_CONFIG,
        "serving_flags": REQUIRED_SERVING_FLAGS,
        "disabled_environment_variables": REQUIRED_DISABLED_ENVIRONMENT,
    }
    for key, expected in expected_deployment.items():
        if deployment[key] != expected:
            raise RuntimeError(f"Deployment provenance mismatch: deployment.{key}")
    for key in ("app_id", "deployment_url", "deployed_at_utc"):
        require_value(deployment[key], f"deployment.{key}")

    smoke = value["smoke"]
    if not isinstance(smoke, dict):
        raise RuntimeError("Deployment provenance smoke block is not an object")
    require_exact_keys(
        smoke,
        {"record_path", "record_sha256", "status", "served_model_ids"},
        "smoke",
    )
    validated_evidence_file(
        smoke["record_path"], smoke["record_sha256"], "smoke.record"
    )
    if smoke["status"] != "pass" or smoke["served_model_ids"] != [MODEL]:
        raise RuntimeError("Deployment smoke evidence did not pass exact-model checks")
    return value


def set_state(**values: Any) -> None:
    STATE.update(values)
    STATE["updated_at_utc"] = utc_now()
    STATE["active_indices"] = sorted(ACTIVE_INDICES)
    atomic_write_json(STATE_PATH, STATE)


def acquire_runner_lock() -> int:
    fd = os.open(LOCK_PATH, os.O_WRONLY | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(fd)
        raise RuntimeError(
            "Another NVFP4 W4A16 shared gate/up-scale control + DFlash streaming runner holds this run lock"
        ) from exc
    return fd


def request_identity() -> dict[str, Any]:
    return {"model": MODEL, **REQUEST_PARAMETERS, "seed": None}


def load_frozen_rows() -> dict[int, list[dict[str, Any]]]:
    if not FROZEN_PATH.is_file() or file_sha256(FROZEN_PATH) != FROZEN_SHA256:
        raise RuntimeError("Frozen dataset is missing or its SHA256 does not match")
    all_rows: list[dict[str, Any]] = []
    with FROZEN_PATH.open("rb") as raw:
        with zstd.ZstdDecompressor().stream_reader(raw) as reader:
            with io.TextIOWrapper(reader, encoding="utf-8") as text:
                for line_number, line in enumerate(text, start=1):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise TypeError(f"Frozen row {line_number} is not an object")
                    all_rows.append(row)
    if len(all_rows) != ROWS_PER_TIER * len(TIERS):
        raise RuntimeError(f"Frozen dataset contains {len(all_rows)} rows, expected 800")

    tiers: dict[int, list[dict[str, Any]]] = {}
    for tier in TIERS:
        rows = [
            row
            for row in all_rows
            if row.get("prompt_source") == "ifbench"
            and isinstance(row.get("constraints"), list)
            and len(row["constraints"]) == tier
        ]
        if len(rows) != ROWS_PER_TIER:
            raise RuntimeError(
                f"Frozen tier n={tier} contains {len(rows)} rows, expected {ROWS_PER_TIER}"
            )
        for index, row in enumerate(rows):
            if row.get("constraint_set") != "test":
                raise RuntimeError(f"n={tier} index={index}: constraint_set is not test")
            if len(row.get("constraint_types") or []) != tier:
                raise RuntimeError(f"n={tier} index={index}: constraint type count mismatch")
            if len(row.get("constraint_groups") or []) != tier:
                raise RuntimeError(f"n={tier} index={index}: constraint group count mismatch")
            if len(row.get("constraint_instructions") or []) != tier:
                raise RuntimeError(
                    f"n={tier} index={index}: constraint instruction count mismatch"
                )
            if not isinstance(row.get("prompt"), str) or not row["prompt"]:
                raise RuntimeError(f"n={tier} index={index}: prompt is empty or non-string")
            data_id = str(row.get("data_id") or row.get("prompt_id") or "")
            # Multi-constraint frozen rows can intentionally share a data_id;
            # exact identity is the ordered tier/index plus prompt SHA256.
            if not data_id:
                raise RuntimeError(f"n={tier} index={index}: missing data_id")
        tiers[tier] = rows
    return tiers


def frozen_metadata(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "prompt_source": str(row.get("prompt_source") or ""),
        "data_id": str(row.get("data_id") or row.get("prompt_id") or ""),
        "n_constraints": len(row["constraints"]),
        "constraint_types": list(row["constraint_types"]),
        "constraint_groups": list(row["constraint_groups"]),
        "constraint_instructions": list(row["constraint_instructions"]),
        "prompt": str(row["prompt"]),
        "constraint_set": str(row.get("constraint_set") or "test"),
    }


def expected_identity(tier: int, index: int, row: dict[str, Any]) -> dict[str, Any]:
    return {
        "n_constraints": tier,
        "prompt_index": index,
        "data_id": str(row.get("data_id") or row.get("prompt_id") or ""),
        "prompt_sha256": sha256_text(str(row["prompt"])),
    }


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
            raise RuntimeError(f"GET metrics returned HTTP {response.status}")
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
        raise RuntimeError(f"Target metrics omit required scheduler gauges: {values}")
    values.setdefault("http_chat_requests_active", 0.0)
    return values


def same_endpoint_runner_processes() -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    own_pid = os.getpid()
    script = str(Path(__file__).resolve())
    for candidate in Path("/proc").iterdir():
        if not candidate.name.isdigit() or int(candidate.name) == own_pid:
            continue
        try:
            raw = (candidate / "cmdline").read_bytes()
            args = [
                part.decode("utf-8", errors="replace")
                for part in raw.split(b"\0")
                if part
            ]
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        joined = "\0".join(args)
        if script in args or BASE_URL in joined or "namazu-nvfp4-w4a16-dflash-server" in joined:
            found.append({"pid": int(candidate.name), "args": args})
    return found


def endpoint_preflight() -> dict[str, Any]:
    competing = same_endpoint_runner_processes()
    if competing:
        raise RuntimeError(f"Competing NVFP4 W4A16 shared gate/up-scale control + DFlash runner processes found: {competing}")
    models = read_url_json(f"{BASE_URL}/v1/models")
    served = [
        item.get("id") for item in models.get("data", []) if isinstance(item, dict)
    ]
    if served != [MODEL]:
        raise RuntimeError(f"Endpoint model mismatch: {served}, expected [{MODEL!r}]")
    metrics = target_metrics()
    if (
        metrics["num_running_reqs_tp0"] != 0
        or metrics["num_queue_reqs_tp0"] != 0
        or metrics["http_chat_requests_active"] != 0
    ):
        raise RuntimeError(f"Endpoint is not exclusive and idle: {metrics}")
    return {
        "checked_at_utc": utc_now(),
        "served_model_ids": served,
        "competing_runner_processes": competing,
        "metrics": metrics,
    }


def tier_dir(tier: int) -> Path:
    return RUN_DIR / f"tier-{tier}"


def start_path(tier: int, index: int, attempt: int) -> Path:
    return tier_dir(tier) / f"index-{index:03d}-attempt-{attempt}-started.json"


def attempt_path(tier: int, index: int, attempt: int) -> Path:
    return tier_dir(tier) / f"index-{index:03d}-attempt-{attempt}.json"


def selected_path(tier: int, index: int) -> Path:
    return tier_dir(tier) / f"index-{index:03d}-selected.json"


def artifact_path(tier: int) -> Path:
    return OUTPUT_DIR / f"ifbench-test-{tier}-{MODEL_SHORT}.jsonl"


def provenance_path(tier: int) -> Path:
    return OUTPUT_DIR / f"PROVENANCE-n{tier}.json"


def audit_path(tier: int) -> Path:
    return OUTPUT_DIR / f"EVALUATION_AUDIT-n{tier}.json"


def eval_log_path(tier: int) -> Path:
    return OUTPUT_DIR / f"evaluation-n{tier}.log"


def network_audit_path(tier: int) -> Path:
    return OUTPUT_DIR / f"JUDGE_NETWORK_AUDIT-n{tier}.json"


def manifest_path(tier: int) -> Path:
    return OUTPUT_DIR / f"SHA256SUMS-n{tier}"


def list_numbered_paths(tier: int, index: int, suffix: str) -> dict[int, Path]:
    prefix = f"index-{index:03d}-attempt-"
    result: dict[int, Path] = {}
    for path in tier_dir(tier).glob(f"{prefix}*{suffix}"):
        name = path.name
        if suffix == ".json" and name.endswith("-started.json"):
            continue
        number_text = name[len(prefix) : len(name) - len(suffix)]
        if not number_text.isdigit():
            raise RuntimeError(f"Malformed attempt filename: {path}")
        number = int(number_text)
        if number in result:
            raise RuntimeError(f"Duplicate attempt number in filenames: {path}")
        result[number] = path
    return result


def validate_record_identity(
    record: dict[str, Any], expected: dict[str, Any], path: Path
) -> None:
    for key, value in expected.items():
        if record.get(key) != value:
            raise RuntimeError(f"Record identity mismatch at {path}: {key}")
    if record.get("request") != request_identity():
        raise RuntimeError(f"Request identity mismatch at {path}")


def load_attempts(
    tier: int,
    index: int,
    expected: dict[str, Any],
    *,
    repair_interrupted: bool,
) -> list[dict[str, Any]]:
    starts = list_numbered_paths(tier, index, "-started.json")
    finals = list_numbered_paths(tier, index, ".json")
    # The final glob also matches -started.json; exclude those explicitly.
    finals = {number: path for number, path in finals.items() if not path.name.endswith("-started.json")}
    numbers = sorted(starts)
    if numbers != list(range(1, len(numbers) + 1)):
        raise RuntimeError(f"Non-contiguous attempt starts for n={tier} index={index}: {numbers}")
    if set(finals) - set(starts):
        raise RuntimeError(f"Final attempt lacks start record for n={tier} index={index}")

    for number in numbers:
        start = read_json(starts[number])
        validate_record_identity(start, expected, starts[number])
        if start.get("schema") != "w4a16-sharedscale-dflash-attempt-start-v1":
            raise RuntimeError(f"Attempt start schema mismatch: {starts[number]}")
        if start.get("attempt_number") != number or start.get("status") != "started":
            raise RuntimeError(f"Malformed attempt start: {starts[number]}")
        if number not in finals and repair_interrupted:
            interrupted = {
                "schema": "w4a16-sharedscale-dflash-attempt-final-v1",
                **expected,
                "attempt_number": number,
                "request": request_identity(),
                "start_path": str(starts[number].relative_to(RUN_DIR)),
                "start_file_sha256": file_sha256(starts[number]),
                "started_at_utc": start["started_at_utc"],
                "completed_at_utc": utc_now(),
                "status": "interrupted_before_resume",
                "successfully_delivered": False,
                "error": {
                    "type": "InterruptedAttempt",
                    "message": "Runner ended before this attempt was durably finalized",
                },
            }
            atomic_create_json(attempt_path(tier, index, number), interrupted)
            finals[number] = attempt_path(tier, index, number)

    if set(finals) != set(starts):
        pending = sorted(set(starts) - set(finals))
        if len(pending) > 1 or (pending and pending != [numbers[-1]]):
            raise RuntimeError(
                f"Invalid pending attempt set for n={tier} index={index}: {pending}"
            )
    records: list[dict[str, Any]] = []
    for number in sorted(finals):
        path = finals[number]
        record = read_json(path)
        validate_record_identity(record, expected, path)
        if record.get("schema") != "w4a16-sharedscale-dflash-attempt-final-v1":
            raise RuntimeError(f"Attempt final schema mismatch: {path}")
        if record.get("attempt_number") != number:
            raise RuntimeError(f"Attempt number mismatch: {path}")
        start = starts[number]
        if (
            record.get("start_path") != str(start.relative_to(RUN_DIR))
            or record.get("start_file_sha256") != file_sha256(start)
        ):
            raise RuntimeError(f"Attempt start hash/path mismatch: {path}")
        records.append(record)
    return records


def make_selected(tier: int, successful: dict[str, Any]) -> dict[str, Any]:
    index = int(successful["prompt_index"])
    attempt_number = int(successful["attempt_number"])
    source = attempt_path(tier, index, attempt_number)
    return {
        "schema": "w4a16-sharedscale-dflash-selected-v1",
        "selection_rule": "first successfully delivered response; no content or score inspection",
        "n_constraints": tier,
        "prompt_index": index,
        "data_id": successful["data_id"],
        "prompt_sha256": successful["prompt_sha256"],
        "selected_attempt_number": attempt_number,
        "attempt_path": str(source.relative_to(RUN_DIR)),
        "attempt_file_sha256": file_sha256(source),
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
    tier: int,
    index: int,
    row: dict[str, Any],
    *,
    repair_interrupted: bool,
) -> dict[str, Any] | None:
    expected = expected_identity(tier, index, row)
    attempts = load_attempts(
        tier, index, expected, repair_interrupted=repair_interrupted
    )
    successes = [item for item in attempts if item.get("successfully_delivered") is True]
    earliest = successes[0] if successes else None
    path = selected_path(tier, index)
    if not path.exists():
        if earliest is None:
            return None
        atomic_create_json(path, make_selected(tier, earliest))
    selected = read_json(path)
    for key, value in expected.items():
        if selected.get(key) != value:
            raise RuntimeError(f"Selected identity mismatch at {path}: {key}")
    if earliest is None:
        raise RuntimeError(f"Selection has no successful attempt: {path}")
    canonical = make_selected(tier, earliest)
    stable_keys = set(canonical) - {"selected_at_utc"}
    if any(selected.get(key) != canonical.get(key) for key in stable_keys):
        raise RuntimeError(f"Selection is not the first successful response: {path}")
    if sha256_text(str(selected["response"])) != selected["response_sha256"]:
        raise RuntimeError(f"Selected response hash mismatch: {path}")
    return selected


def prepare_tier_state(
    tier: int, rows: list[dict[str, Any]]
) -> dict[int, dict[str, Any]]:
    directory = tier_dir(tier)
    directory.mkdir(parents=True, exist_ok=True)
    os.chmod(directory, 0o700)
    selected: dict[int, dict[str, Any]] = {}
    for index, row in enumerate(rows):
        value = validate_selected(
            tier, index, row, repair_interrupted=True
        )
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
    return {
        str(key).lower(): str(value)
        for key, value in headers.items()
        if str(key).lower() in allowed
    }


async def one_attempt(
    session: aiohttp.ClientSession,
    tier: int,
    index: int,
    row: dict[str, Any],
    attempt_number: int,
) -> dict[str, Any]:
    identity = expected_identity(tier, index, row)
    started_record = {
        "schema": "w4a16-sharedscale-dflash-attempt-start-v1",
        **identity,
        "attempt_number": attempt_number,
        "started_at_utc": utc_now(),
        "request": request_identity(),
        "status": "started",
    }
    started_file = start_path(tier, index, attempt_number)
    atomic_create_json(started_file, started_record)
    set_state(
        last_attempt={
            "tier": tier,
            "index": index,
            "attempt": attempt_number,
            "status": "started",
        }
    )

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
        "messages": [{"role": "user", "content": str(row["prompt"])}],
        **REQUEST_PARAMETERS,
    }
    try:
        async with session.post(
            f"{BASE_URL}/v1/chat/completions", json=payload
        ) as response:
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
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        raise RuntimeError(f"Unexpected SSE line prefix: {line[:100]}")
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
                        if len(choices) != 1 or choices[0].get("index", 0) != 0:
                            raise RuntimeError("SSE event violates n=1 choice identity")
                        choice = choices[0]
                        delta = choice.get("delta") or {}
                        if not isinstance(delta, dict):
                            raise TypeError("SSE choice delta is not an object")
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
        # The immutable start record intentionally remains for content-blind repair.
        raise
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}

    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    delivered = (
        error is None
        and http_status == 200
        and done_received
        and finish_reason in {"stop", "length"}
        and choice_event_count > 0
        and metadata.get("model") == MODEL
        and isinstance(usage, dict)
    )
    final_record = {
        "schema": "w4a16-sharedscale-dflash-attempt-final-v1",
        **identity,
        "attempt_number": attempt_number,
        "request": request_identity(),
        "start_path": str(started_file.relative_to(RUN_DIR)),
        "start_file_sha256": file_sha256(started_file),
        "started_at_utc": started_record["started_at_utc"],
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
    final_file = attempt_path(tier, index, attempt_number)
    atomic_create_json(final_file, final_record)
    set_state(
        last_attempt={
            "tier": tier,
            "index": index,
            "attempt": attempt_number,
            "status": final_record["status"],
            "finish_reason": finish_reason,
            "attempt_file_sha256": file_sha256(final_file),
        }
    )
    return final_record


async def generate_index(
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    tier: int,
    index: int,
    row: dict[str, Any],
) -> dict[str, Any]:
    existing = validate_selected(
        tier, index, row, repair_interrupted=False
    )
    if existing is not None:
        return existing
    attempts = load_attempts(
        tier,
        index,
        expected_identity(tier, index, row),
        repair_interrupted=False,
    )
    next_attempt = len(attempts) + 1
    if next_attempt > MAX_ATTEMPTS:
        raise RuntimeError(
            f"n={tier} index={index} exhausted {MAX_ATTEMPTS} delivery attempts"
        )
    async with semaphore:
        ACTIVE_INDICES.add(index)
        set_state(stage="target_generation", current_tier=tier)
        try:
            for number in range(next_attempt, MAX_ATTEMPTS + 1):
                result = await one_attempt(session, tier, index, row, number)
                if result["successfully_delivered"]:
                    selected = make_selected(tier, result)
                    atomic_create_json(selected_path(tier, index), selected)
                    STATE["tier_selected_counts"][str(tier)] = (
                        int(STATE["tier_selected_counts"].get(str(tier), 0)) + 1
                    )
                    set_state(
                        last_selected={
                            "tier": tier,
                            "index": index,
                            "attempt": number,
                            "finish_reason": result["finish_reason"],
                            "selected_file_sha256": file_sha256(
                                selected_path(tier, index)
                            ),
                        }
                    )
                    return selected
                if number < MAX_ATTEMPTS:
                    await asyncio.sleep(1)
            raise RuntimeError(
                f"n={tier} index={index} failed all {MAX_ATTEMPTS} attempts"
            )
        finally:
            ACTIVE_INDICES.discard(index)
            set_state(stage="target_generation", current_tier=tier)


async def generate_tier(
    tier: int, rows: list[dict[str, Any]]
) -> dict[int, dict[str, Any]]:
    selected = prepare_tier_state(tier, rows)
    STATE["tier_selected_counts"][str(tier)] = len(selected)
    set_state(stage="target_generation", current_tier=tier)
    if len(selected) == ROWS_PER_TIER:
        return selected

    proof = endpoint_preflight()
    STATE["exclusive_endpoint_checks"].append({"tier": tier, **proof})
    set_state(stage="target_generation", current_tier=tier)
    timeout = aiohttp.ClientTimeout(
        total=TARGET_TIMEOUT_SECONDS,
        connect=120,
        sock_connect=120,
        sock_read=900,
    )
    connector = aiohttp.TCPConnector(
        limit=MAX_CONCURRENCY, limit_per_host=MAX_CONCURRENCY
    )
    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        tasks = [
            generate_index(session, semaphore, tier, index, row)
            for index, row in enumerate(rows)
            if index not in selected
        ]
        await asyncio.gather(*tasks)
    selected = prepare_tier_state(tier, rows)
    if len(selected) != ROWS_PER_TIER:
        raise RuntimeError(
            f"n={tier} generation ended with {len(selected)}/{ROWS_PER_TIER} selections"
        )
    return selected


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
        "streaming_provenance": {
            "selection_rule": "first successfully delivered response; no content or score inspection",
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
    if len(dataset) != ROWS_PER_TIER:
        raise RuntimeError(
            f"JFBench loaded {len(dataset)} rows for n={tier}, expected {ROWS_PER_TIER}"
        )
    for index, (raw, item) in enumerate(zip(raw_rows, dataset, strict=True)):
        if item.meta_data.__dict__ != frozen_metadata(raw):
            raise RuntimeError(
                f"JFBench/frozen identity or order mismatch for n={tier} index={index}"
            )
    return dataset


def final_manifest_members(tier: int) -> list[Path]:
    return [
        artifact_path(tier),
        provenance_path(tier),
        audit_path(tier),
        eval_log_path(tier),
        network_audit_path(tier),
    ]


def verify_tier_manifest(tier: int) -> bool:
    manifest = manifest_path(tier)
    if not manifest.is_file():
        return False
    expected = {path.name for path in final_manifest_members(tier)}
    seen: set[str] = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        parts = line.split("  ", 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise RuntimeError(f"Malformed n={tier} manifest line: {line!r}")
        digest, name = parts
        if name in seen or "/" in name or name not in expected:
            raise RuntimeError(f"Unexpected/duplicate n={tier} manifest entry: {name}")
        path = OUTPUT_DIR / name
        if not path.is_file() or file_sha256(path) != digest:
            raise RuntimeError(f"n={tier} manifest hash mismatch: {name}")
        seen.add(name)
    if seen != expected:
        raise RuntimeError(f"n={tier} manifest members mismatch: {seen}")
    audit = read_json(audit_path(tier))
    provenance = read_json(provenance_path(tier))
    network = read_json(network_audit_path(tier))
    if (
        audit.get("row_count") != ROWS_PER_TIER
        or audit.get("null_result_count") != 0
        or audit.get("mapping_error_count") != 0
    ):
        raise RuntimeError(f"n={tier} sealed audit is incomplete")
    if provenance.get("status") != "evaluated_and_validated":
        raise RuntimeError(f"n={tier} sealed provenance is not final")
    if provenance.get("runner", {}).get("config_sha256") != file_sha256(CONFIG_PATH):
        raise RuntimeError(f"n={tier} sealed provenance/config mismatch")
    if (
        network.get("target_generation_call_attempts") != 0
        or network.get("unexpected_llm_call_attempts") != 0
        or network.get("judge_logical_async_ask_calls", 0) <= 0
        or network.get("judge_logical_async_ask_calls")
        != network.get("judge_logical_async_ask_calls_completed")
    ):
        raise RuntimeError(f"n={tier} sealed judge network audit is invalid")
    return True


def materialize_tier(
    tier: int,
    raw_rows: list[dict[str, Any]],
    dataset: list[Any],
    selected: dict[int, dict[str, Any]],
) -> tuple[list[str], dict[str, Any]]:
    result = artifact_path(tier)
    provenance_file = provenance_path(tier)
    conflicting = [
        path
        for path in final_manifest_members(tier) + [manifest_path(tier)]
        if path.exists()
    ]
    if conflicting:
        raise RuntimeError(
            f"n={tier} partial/final output exists without a valid manifest: {conflicting}"
        )
    rows: list[dict[str, Any]] = []
    exact_responses: list[str] = []
    identities: list[dict[str, Any]] = []
    for index, (raw, benchmark_data) in enumerate(
        zip(raw_rows, dataset, strict=True)
    ):
        chosen = selected.get(index)
        if chosen is None:
            raise RuntimeError(f"n={tier} index={index}: selection missing")
        validated = validate_selected(
            tier, index, raw, repair_interrupted=False
        )
        if validated is None or validated != chosen:
            raise RuntimeError(f"n={tier} index={index}: selection changed")
        expected = expected_identity(tier, index, raw)
        for key, value in expected.items():
            if chosen.get(key) != value:
                raise RuntimeError(
                    f"n={tier} index={index}: selected/frozen mismatch for {key}"
                )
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
    if len(rows) != ROWS_PER_TIER:
        raise RuntimeError(f"n={tier} materialization row count is not 200")
    atomic_write_jsonl(result, rows)
    identity_payload = json.dumps(
        identities, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    provenance = {
        "schema": "w4a16-sharedscale-dflash-tier-provenance-v1",
        "status": "generation_materialized_evaluation_pending",
        "scientific_label": SCIENTIFIC_LABEL,
        "materialized_at_utc": utc_now(),
        "tier": tier,
        "runner": {
            "run_directory": str(RUN_DIR),
            "script_path": str(Path(__file__).resolve()),
            "script_sha256": file_sha256(Path(__file__).resolve()),
            "config_path": str(CONFIG_PATH),
            "config_sha256": file_sha256(CONFIG_PATH),
            "runner_pid_pointer_path": str(PID_PATH),
            "runner_pid_pointer_sha256": file_sha256(PID_PATH),
            "state_path": str(STATE_PATH),
            "state_sha256_at_materialization": file_sha256(STATE_PATH),
        },
        "frozen": {
            "path": str(FROZEN_PATH),
            "sha256": FROZEN_SHA256,
            "ordered_rows": ROWS_PER_TIER,
        },
        "deployment_provenance": read_json(CONFIG_PATH)[
            "deployment_provenance"
        ],
        "generation": {
            "endpoint": TARGET_API_BASE,
            "model": MODEL,
            "model_short": MODEL_SHORT,
            "parameters": REQUEST_PARAMETERS,
            "seed": None,
            "timeout_seconds": TARGET_TIMEOUT_SECONDS,
            "max_concurrency": MAX_CONCURRENCY,
            "max_attempts": MAX_ATTEMPTS,
            "selection_rule": "first successfully delivered response; no content or score inspection",
            "selected_count": ROWS_PER_TIER,
            "selected_identity_records_sha256": sha256_bytes(identity_payload),
            "responses_sha256_null_delimited_utf8": sha256_bytes(
                b"\0".join(value.encode("utf-8") for value in exact_responses)
            ),
        },
        "evaluation": {
            "with_generate": False,
            "with_eval": True,
            "override": True,
            "judge_endpoint": JUDGE_BASE_URL,
            "judge_model": JUDGE_MODEL,
            "judge_reasoning_effort": "medium",
            "judge_timeout_seconds": JUDGE_TIMEOUT_SECONDS,
            "hard_target_network_guard": True,
        },
        "output": {
            "result_path": str(result),
            "generation_stage_sha256": file_sha256(result),
            "generation_stage_rows": ROWS_PER_TIER,
            "generation_stage_null_results": ROWS_PER_TIER,
        },
    }
    atomic_write_json(provenance_file, provenance)
    return exact_responses, provenance


def validate_materialized_rows(
    tier: int,
    raw_rows: list[dict[str, Any]],
    dataset: list[Any],
) -> tuple[list[str], str]:
    result = artifact_path(tier)
    try:
        rows = [
            json.loads(line)
            for line in result.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"n={tier} artifact is not valid complete JSONL") from exc
    if len(rows) != ROWS_PER_TIER:
        raise RuntimeError(f"n={tier} artifact has {len(rows)} rows, expected 200")
    exact_responses: list[str] = []
    result_states: list[str] = []
    for index, (result_row, raw, benchmark_data) in enumerate(
        zip(rows, raw_rows, dataset, strict=True)
    ):
        selected = validate_selected(
            tier, index, raw, repair_interrupted=False
        )
        if selected is None:
            raise RuntimeError(f"n={tier} index={index}: selected response disappeared")
        response = str(selected["response"])
        exact_responses.append(response)
        if result_row.get("prompt_index") != index:
            raise RuntimeError(f"n={tier} index={index}: artifact order/index mismatch")
        if result_row.get("model") != MODEL or result_row.get("model_short") != MODEL_SHORT:
            raise RuntimeError(f"n={tier} index={index}: artifact model mismatch")
        if result_row.get("response") != response:
            raise RuntimeError(f"n={tier} index={index}: artifact response mismatch")
        for key, value in benchmark_data.meta_data.__dict__.items():
            if result_row.get(key) != value:
                raise RuntimeError(
                    f"n={tier} index={index}: artifact metadata mismatch for {key}"
                )
        result_states.append(
            "null" if result_row.get("results") is None else "evaluated"
        )
    states = set(result_states)
    if states == {"null"}:
        return exact_responses, "null"
    if states == {"evaluated"}:
        return exact_responses, "evaluated"
    raise RuntimeError(f"n={tier} artifact contains mixed null/evaluated results")


def load_or_materialize_tier(
    tier: int,
    raw_rows: list[dict[str, Any]],
    dataset: list[Any],
    selected: dict[int, dict[str, Any]],
) -> tuple[list[str], dict[str, Any], bool]:
    result = artifact_path(tier)
    provenance_file = provenance_path(tier)
    if not result.exists() and not provenance_file.exists():
        responses, provenance = materialize_tier(
            tier, raw_rows, dataset, selected
        )
        return responses, provenance, False
    if result.exists() != provenance_file.exists():
        raise RuntimeError(f"n={tier} only one of artifact/provenance exists")
    provenance = read_json(provenance_file)
    if provenance.get("schema") != "w4a16-sharedscale-dflash-tier-provenance-v1":
        raise RuntimeError(f"n={tier} provenance schema mismatch")
    if provenance.get("tier") != tier:
        raise RuntimeError(f"n={tier} provenance tier mismatch")
    if provenance.get("frozen", {}).get("sha256") != FROZEN_SHA256:
        raise RuntimeError(f"n={tier} provenance frozen hash mismatch")
    if provenance.get("runner", {}).get("script_sha256") != file_sha256(
        Path(__file__).resolve()
    ):
        raise RuntimeError(f"n={tier} provenance runner hash mismatch")
    if provenance.get("runner", {}).get("config_sha256") != file_sha256(CONFIG_PATH):
        raise RuntimeError(f"n={tier} provenance config hash mismatch")
    exact_responses, state = validate_materialized_rows(tier, raw_rows, dataset)
    if state == "null":
        if (
            provenance.get("status") != "generation_materialized_evaluation_pending"
            or provenance.get("output", {}).get("generation_stage_sha256")
            != file_sha256(result)
        ):
            raise RuntimeError(f"n={tier} null artifact/provenance mismatch")
        return exact_responses, provenance, False
    if provenance.get("status") not in {
        "generation_materialized_evaluation_pending",
        "evaluated_and_validated",
    }:
        raise RuntimeError(f"n={tier} evaluated artifact provenance status mismatch")
    return exact_responses, provenance, True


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


def next_judge_invocation(tier: int) -> int:
    existing: list[int] = []
    for path in tier_dir(tier).glob("judge-invocation-*-started.json"):
        value = path.name.removeprefix("judge-invocation-").removesuffix("-started.json")
        if not value.isdigit():
            raise RuntimeError(f"Malformed judge invocation filename: {path}")
        existing.append(int(value))
    existing.sort()
    if existing != list(range(1, len(existing) + 1)):
        raise RuntimeError(f"Non-contiguous judge invocation history for n={tier}")
    return len(existing) + 1


async def judge_only(tier: int, dataset: list[Any]) -> dict[str, Any]:
    invocation = next_judge_invocation(tier)
    start_file = tier_dir(tier) / f"judge-invocation-{invocation}-started.json"
    progress_file = tier_dir(tier) / f"judge-invocation-{invocation}-network.json"
    started = {
        "schema": "w4a16-sharedscale-dflash-judge-invocation-start-v1",
        "tier": tier,
        "invocation": invocation,
        "started_at_utc": utc_now(),
        "artifact_sha256_before_judge": file_sha256(artifact_path(tier)),
        "config_sha256": file_sha256(CONFIG_PATH),
        "judge": {
            "endpoint": JUDGE_BASE_URL,
            "model": JUDGE_MODEL,
            "reasoning_effort": "medium",
            "timeout_seconds": JUDGE_TIMEOUT_SECONDS,
        },
        "with_generate": False,
        "with_eval": True,
        "override": True,
        "hard_target_network_guard": True,
    }
    atomic_create_json(start_file, started)
    network: dict[str, Any] = {
        "schema": "w4a16-sharedscale-dflash-judge-network-audit-v1",
        "tier": tier,
        "invocation": invocation,
        "started_at_utc": started["started_at_utc"],
        "start_path": str(start_file.relative_to(RUN_DIR)),
        "start_file_sha256": file_sha256(start_file),
        "judge_logical_async_ask_calls": 0,
        "judge_logical_async_ask_calls_completed": 0,
        "judge_prompt_count": 0,
        "judge_call_failures": 0,
        "target_generation_call_attempts": 0,
        "unexpected_llm_call_attempts": 0,
        "observed_endpoints": {},
        "evaluate_model_returned": False,
        "returned_target_client_is_none": None,
        "status": "active",
    }
    atomic_write_json(progress_file, network)
    original = LLMClient.async_ask

    async def guarded(
        self: LLMClient,
        prompts: list[str],
        *,
        use_tqdm: bool = False,
    ) -> tuple[list[str], list[Any]]:
        endpoint = str(self.base_url or "")
        key = f"{endpoint}|{self.model}"
        network["observed_endpoints"][key] = (
            network["observed_endpoints"].get(key, 0) + 1
        )
        if self.model == MODEL or endpoint.rstrip("/") == TARGET_API_BASE.rstrip("/"):
            network["target_generation_call_attempts"] += 1
            atomic_write_json(progress_file, network)
            raise RuntimeError("Hard guard blocked target call during judge-only stage")
        if self.model != JUDGE_MODEL or endpoint.rstrip("/") != JUDGE_BASE_URL.rstrip("/"):
            network["unexpected_llm_call_attempts"] += 1
            atomic_write_json(progress_file, network)
            raise RuntimeError(f"Hard guard blocked unexpected LLM call: {key}")
        network["judge_logical_async_ask_calls"] += 1
        network["judge_prompt_count"] += len(prompts)
        atomic_write_json(progress_file, network)
        try:
            result = await original(self, prompts, use_tqdm=use_tqdm)
        except BaseException:
            network["judge_call_failures"] += 1
            atomic_write_json(progress_file, network)
            raise
        network["judge_logical_async_ask_calls_completed"] += 1
        atomic_write_json(progress_file, network)
        return result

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
        network["evaluate_model_returned"] = True
        network["returned_target_client_is_none"] = returned is None
        network["completed_at_utc"] = utc_now()
        network["status"] = "complete"
        atomic_write_json(progress_file, network)
    finally:
        LLMClient.async_ask = original
    if (
        returned is not None
        or network["target_generation_call_attempts"]
        or network["unexpected_llm_call_attempts"]
        or network["judge_call_failures"]
        or network["judge_logical_async_ask_calls"] <= 0
        or network["judge_logical_async_ask_calls"]
        != network["judge_logical_async_ask_calls_completed"]
    ):
        raise RuntimeError(f"n={tier} judge network audit failed: {network}")
    network["progress_path"] = str(progress_file.relative_to(RUN_DIR))
    network["progress_file_sha256"] = file_sha256(progress_file)
    atomic_create_json(network_audit_path(tier), network)
    return network


def recover_network_audit_after_evaluated_artifact(tier: int) -> dict[str, Any]:
    final = network_audit_path(tier)
    if final.is_file():
        return read_json(final)
    progress_files = list(tier_dir(tier).glob("judge-invocation-*-network.json"))
    if not progress_files:
        raise RuntimeError(f"n={tier} evaluated artifact lacks judge network evidence")
    def invocation_number(path: Path) -> int:
        value = path.name.removeprefix("judge-invocation-").removesuffix(
            "-network.json"
        )
        if not value.isdigit():
            raise RuntimeError(f"Malformed judge network filename: {path}")
        return int(value)

    progress = max(progress_files, key=invocation_number)
    network = read_json(progress)
    if (
        network.get("target_generation_call_attempts") != 0
        or network.get("unexpected_llm_call_attempts") != 0
        or network.get("judge_call_failures") != 0
        or network.get("judge_logical_async_ask_calls", 0) <= 0
        or network.get("judge_logical_async_ask_calls")
        != network.get("judge_logical_async_ask_calls_completed")
    ):
        raise RuntimeError(
            f"n={tier} cannot recover incomplete/unsafe judge network evidence"
        )
    network["status"] = "recovered_after_evaluated_artifact_write"
    network["recovered_at_utc"] = utc_now()
    network["progress_path"] = str(progress.relative_to(RUN_DIR))
    network["progress_file_sha256"] = file_sha256(progress)
    atomic_create_json(final, network)
    return network


def validate_final(
    tier: int,
    raw_rows: list[dict[str, Any]],
    dataset: list[Any],
    exact_responses: list[str],
    network: dict[str, Any],
) -> dict[str, Any]:
    if (
        network.get("target_generation_call_attempts") != 0
        or network.get("unexpected_llm_call_attempts") != 0
        or network.get("judge_call_failures") != 0
        or network.get("judge_logical_async_ask_calls", 0) <= 0
        or network.get("judge_logical_async_ask_calls")
        != network.get("judge_logical_async_ask_calls_completed")
    ):
        raise RuntimeError(f"n={tier} final network audit is unsafe or incomplete")
    result = artifact_path(tier)
    rows = [
        json.loads(line)
        for line in result.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) != ROWS_PER_TIER:
        raise RuntimeError(f"n={tier} final row count {len(rows)} != 200")
    indices = [int(row["prompt_index"]) for row in rows]
    if indices != list(range(ROWS_PER_TIER)) or len(set(indices)) != ROWS_PER_TIER:
        raise RuntimeError(f"n={tier} prompt indices are not exact ordered 0..199")

    null_results = 0
    non_boolean_results = 0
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
        for key, value in benchmark_data.meta_data.__dict__.items():
            if row.get(key) != value:
                mapping_errors.append(f"{index}:{key}")
        if row.get("response") != response:
            mapping_errors.append(f"{index}:response")
        results = row.get("results")
        if results is None:
            null_results += 1
            continue
        if not isinstance(results, dict) or len(results) != tier:
            non_boolean_results += 1
            continue
        if set(results) != set(raw["constraint_types"]):
            mapping_errors.append(f"{index}:result_keys")
        values = list(results.values())
        if any(type(value) is not bool for value in values):
            non_boolean_results += 1
            continue
        passed += int(all(values))
        individual_true += sum(1 for value in values if value)
        empty += int(not str(row.get("response") or "").strip())
        details = row.get("response_details")
        if not isinstance(details, dict) or len(details.get("choices") or []) != 1:
            mapping_errors.append(f"{index}:response_details")
        else:
            finish = details["choices"][0].get("finish_reason")
            finishes[str(finish) if finish is not None else "unknown"] += 1
    if mapping_errors or null_results or non_boolean_results:
        raise RuntimeError(
            f"n={tier} final validation failed mapping={mapping_errors[:20]} "
            f"null={null_results} non_boolean={non_boolean_results}"
        )
    if sum(finishes.values()) != ROWS_PER_TIER or set(finishes) - {"stop", "length"}:
        raise RuntimeError(f"n={tier} invalid finish diagnostics: {dict(finishes)}")

    log_text = eval_log_path(tier).read_text(encoding="utf-8")
    evaluation_exceptions = log_text.count("Evaluation fails for ID")
    if evaluation_exceptions:
        raise RuntimeError(f"n={tier} JFBench logged evaluation exceptions")
    audit = {
        "schema": "w4a16-sharedscale-dflash-tier-audit-v1",
        "validated_at_utc": utc_now(),
        "tier": tier,
        "result_path": str(result),
        "result_sha256": file_sha256(result),
        "frozen_path": str(FROZEN_PATH),
        "frozen_sha256": FROZEN_SHA256,
        "runner_script_sha256": file_sha256(Path(__file__).resolve()),
        "config_sha256": file_sha256(CONFIG_PATH),
        "row_count": ROWS_PER_TIER,
        "unique_prompt_indices": ROWS_PER_TIER,
        "prompt_index_range": [0, ROWS_PER_TIER - 1],
        "exact_frozen_metadata_mappings": ROWS_PER_TIER,
        "exact_selected_responses": ROWS_PER_TIER,
        "mapping_error_count": 0,
        "null_result_count": 0,
        "non_boolean_result_count": 0,
        "passed": passed,
        "failed": ROWS_PER_TIER - passed,
        "score": passed / ROWS_PER_TIER,
        "score_percent": 100.0 * passed / ROWS_PER_TIER,
        "individual_constraints_true": individual_true,
        "individual_constraints_total": ROWS_PER_TIER * tier,
        "individual_score": individual_true / (ROWS_PER_TIER * tier),
        "empty_final_count": empty,
        "finish_reasons": dict(finishes),
        "evaluation_exception_log_count": evaluation_exceptions,
        "judge_retry_warning_log_count": log_text.count(
            "Error querying vllm for prompt"
        ),
        "network_audit_path": str(network_audit_path(tier)),
        "network_audit_sha256": file_sha256(network_audit_path(tier)),
        "network_audit": network,
    }
    atomic_write_json(audit_path(tier), audit)
    return audit


def finalize_tier(
    tier: int, provenance: dict[str, Any], audit: dict[str, Any]
) -> None:
    provenance["evaluated_at_utc"] = utc_now()
    provenance["output"]["final_sha256"] = audit["result_sha256"]
    provenance["output"]["final_rows"] = ROWS_PER_TIER
    provenance["output"]["final_null_results"] = 0
    provenance["evaluation_result"] = {
        "passed": audit["passed"],
        "failed": audit["failed"],
        "score": audit["score"],
        "individual_constraints_true": audit["individual_constraints_true"],
        "individual_constraints_total": audit["individual_constraints_total"],
        "judge_network_audit_path": str(network_audit_path(tier)),
        "judge_network_audit_sha256": file_sha256(network_audit_path(tier)),
        "target_generation_call_attempts_during_judge": audit["network_audit"][
            "target_generation_call_attempts"
        ],
        "judge_logical_async_ask_calls": audit["network_audit"][
            "judge_logical_async_ask_calls"
        ],
        "judge_prompt_count": audit["network_audit"]["judge_prompt_count"],
    }
    provenance["runner"]["state_sha256_before_finalization"] = file_sha256(STATE_PATH)
    provenance["status"] = "evaluated_and_validated"
    atomic_write_json(provenance_path(tier), provenance)
    members = final_manifest_members(tier)
    for path in members:
        if not path.is_file():
            raise RuntimeError(f"n={tier} final manifest member missing: {path}")
        os.chmod(path, 0o600)
    lines = [
        f"{file_sha256(path)}  {path.name}"
        for path in sorted(members, key=lambda item: item.name)
    ]
    atomic_create_bytes(
        manifest_path(tier), ("\n".join(lines) + "\n").encode("utf-8")
    )
    if not verify_tier_manifest(tier):
        raise RuntimeError(f"n={tier} manifest verification did not pass")


async def evaluate_tier(
    tier: int,
    raw_rows: list[dict[str, Any]],
    selected: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    if verify_tier_manifest(tier):
        return read_json(audit_path(tier))
    dataset = load_jfbench_tier(tier, raw_rows)
    exact_responses, provenance, already_evaluated = load_or_materialize_tier(
        tier, raw_rows, dataset, selected
    )
    set_state(stage="judge_only", current_tier=tier)
    log_path = eval_log_path(tier)
    if already_evaluated:
        if not log_path.is_file():
            raise RuntimeError(f"n={tier} evaluated artifact lacks evaluation log")
        network = recover_network_audit_after_evaluated_artifact(tier)
    else:
        if network_audit_path(tier).exists():
            raise RuntimeError(
                f"n={tier} null artifact unexpectedly has a final network audit"
            )
        fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8", buffering=1) as log:
            old_stdout, old_stderr = sys.stdout, sys.stderr
            sys.stdout, sys.stderr = Tee(old_stdout, log), Tee(old_stderr, log)
            try:
                print(
                    f"JFBench NVFP4 W4A16 shared gate/up-scale control + DFlash n={tier}: with_generate=false, "
                    "with_eval=true, override=true; hard target network guard active",
                    flush=True,
                )
                network = await judge_only(tier, dataset)
            finally:
                sys.stdout, sys.stderr = old_stdout, old_stderr
    audit = validate_final(
        tier, raw_rows, dataset, exact_responses, network
    )
    finalize_tier(tier, provenance, audit)
    return audit


def expected_config(
    tiers: dict[int, list[dict[str, Any]]],
    deployment_provenance: dict[str, Any],
    deployment_provenance_sha256: str,
) -> dict[str, Any]:
    script = Path(__file__).resolve()
    return {
        "schema": "w4a16-sharedscale-dflash-frozen-jfbench-config-v1",
        "scientific_label": SCIENTIFIC_LABEL,
        "run_directory": str(RUN_DIR),
        "runner_script": str(script),
        "runner_script_sha256": file_sha256(script),
        "output_directory": str(OUTPUT_DIR),
        "predeployment": {
            "config_path": str(PREDEPLOY_CONFIG_PATH),
            "config_sha256": file_sha256(PREDEPLOY_CONFIG_PATH),
            "deployment_provenance_template_path": str(
                DEPLOYMENT_PROVENANCE_TEMPLATE_PATH
            ),
            "deployment_provenance_template_sha256": file_sha256(
                DEPLOYMENT_PROVENANCE_TEMPLATE_PATH
            ),
        },
        "deployment_provenance": {
            "path": str(DEPLOYMENT_PROVENANCE_PATH),
            "sha256": deployment_provenance_sha256,
            "validated": deployment_provenance,
        },
        "tiers": list(TIERS),
        "rows_per_tier": {str(tier): len(tiers[tier]) for tier in TIERS},
        "frozen": {"path": str(FROZEN_PATH), "sha256": FROZEN_SHA256},
        "generation": {
            "endpoint": TARGET_API_BASE,
            "model": MODEL,
            "model_short": MODEL_SHORT,
            "parameters": REQUEST_PARAMETERS,
            "model_seed": None,
            "transport": "OpenAI-compatible SSE streaming with usage",
            "timeout_seconds": TARGET_TIMEOUT_SECONDS,
            "max_concurrency": MAX_CONCURRENCY,
            "max_attempts": MAX_ATTEMPTS,
            "selection_rule": "first successfully delivered response; no content or score inspection",
            "immutable_records": [
                "attempt start",
                "attempt final",
                "first-success selection",
            ],
        },
        "judge": {
            "endpoint": JUDGE_BASE_URL,
            "model": JUDGE_MODEL,
            "reasoning_effort": "medium",
            "timeout_seconds": JUDGE_TIMEOUT_SECONDS,
            "with_generate": False,
            "with_eval": True,
            "override": True,
            "hard_target_network_guard": True,
        },
    }


def expected_predeploy_config(
    tiers: dict[int, list[dict[str, Any]]]
) -> dict[str, Any]:
    script = Path(__file__).resolve()
    return {
        "schema": "w4a16-sharedscale-dflash-predeploy-config-v1",
        "status": "predeployment_only_not_launch_authority",
        "scientific_label": SCIENTIFIC_LABEL,
        "runner_script": str(script),
        "runner_script_sha256": file_sha256(script),
        "planned_output_directory": str(OUTPUT_DIR),
        "frozen": {
            "path": str(FROZEN_PATH),
            "sha256": FROZEN_SHA256,
            "tiers": list(TIERS),
            "rows_per_tier": {
                str(tier): len(tiers[tier]) for tier in TIERS
            },
        },
        "generation_contract": {
            "endpoint": TARGET_API_BASE,
            "model": MODEL,
            "model_short": MODEL_SHORT,
            "parameters": REQUEST_PARAMETERS,
            "model_seed": None,
            "timeout_seconds": TARGET_TIMEOUT_SECONDS,
            "max_concurrency": MAX_CONCURRENCY,
            "max_attempts": MAX_ATTEMPTS,
            "selection_rule": (
                "first successfully delivered response; no content or score inspection"
            ),
        },
        "judge_contract": {
            "endpoint": JUDGE_BASE_URL,
            "model": JUDGE_MODEL,
            "reasoning_effort": "medium",
            "timeout_seconds": JUDGE_TIMEOUT_SECONDS,
            "with_generate": False,
            "with_eval": True,
            "override": True,
            "hard_target_network_guard": True,
        },
        "expected_source": {
            "serve_path": str(SERVE_PATH),
            "serve_sha256": EXPECTED_SERVE_SHA256,
            "branch_name": EXPECTED_BRANCH_NAME,
            "branch_commit": EXPECTED_BRANCH_COMMIT,
        },
        "required_deployment": {
            "modal_workspace": EXPECTED_MODAL_WORKSPACE,
            "modal_environment": EXPECTED_MODAL_ENVIRONMENT,
            "app_name": EXPECTED_MODAL_APP_NAME,
            "endpoint": TARGET_API_BASE,
            "model": MODEL,
            "gpu": EXPECTED_GPU_CONFIG,
            "serving_flags": REQUIRED_SERVING_FLAGS,
            "disabled_environment_variables": REQUIRED_DISABLED_ENVIRONMENT,
        },
        "provenance_gate": {
            "runtime_path": str(DEPLOYMENT_PROVENANCE_PATH),
            "template_path": str(DEPLOYMENT_PROVENANCE_TEMPLATE_PATH),
            "template_sha256": file_sha256(DEPLOYMENT_PROVENANCE_TEMPLATE_PATH),
            "required_before_launch": True,
            "validation_precedes_endpoint_and_result_mutation": True,
        },
    }


def validate_predeploy_artifacts(
    tiers: dict[int, list[dict[str, Any]]]
) -> dict[str, Any]:
    if not DEPLOYMENT_PROVENANCE_TEMPLATE_PATH.is_file():
        raise RuntimeError("Deployment provenance template is missing")
    template = read_json(DEPLOYMENT_PROVENANCE_TEMPLATE_PATH)
    if template != expected_deployment_provenance_template():
        raise RuntimeError("Deployment provenance template does not match runner")
    if not PREDEPLOY_CONFIG_PATH.is_file():
        raise RuntimeError("PREDEPLOY_CONFIG.json is missing")
    actual = read_json(PREDEPLOY_CONFIG_PATH)
    expected = expected_predeploy_config(tiers)
    if actual != expected:
        raise RuntimeError("PREDEPLOY_CONFIG.json does not match runner/contracts")
    return actual


def ensure_config(
    tiers: dict[int, list[dict[str, Any]]],
    deployment_provenance: dict[str, Any],
    deployment_provenance_sha256: str,
) -> dict[str, Any]:
    validate_predeploy_artifacts(tiers)
    if file_sha256(DEPLOYMENT_PROVENANCE_PATH) != deployment_provenance_sha256:
        raise RuntimeError("Deployment provenance changed during launch validation")
    expected = expected_config(
        tiers, deployment_provenance, deployment_provenance_sha256
    )
    if CONFIG_PATH.exists():
        actual = read_json(CONFIG_PATH)
        if actual != expected:
            raise RuntimeError(
                "Existing immutable CONFIG does not match this runner/source/constants"
            )
    else:
        atomic_create_json(CONFIG_PATH, expected)
    if read_json(CONFIG_PATH) != expected:
        raise RuntimeError("CONFIG verification failed immediately after creation")
    return expected


def validate_previous_state(config_sha256: str, source_sha256: str) -> str | None:
    if not STATE_PATH.exists():
        return None
    previous_sha256 = file_sha256(STATE_PATH)
    previous = read_json(STATE_PATH)
    if (
        previous.get("config_sha256") != config_sha256
        or previous.get("runner_script_sha256") != source_sha256
    ):
        raise RuntimeError("Previous STATE pin does not match current config/source")
    return previous_sha256


def write_launch_records(
    config_sha256: str,
    source_sha256: str,
    previous_state_sha256: str | None,
    deployment_provenance_sha256: str,
) -> dict[str, Any]:
    LAUNCH_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(LAUNCH_DIR, 0o700)
    launch = {
        "schema": "w4a16-sharedscale-dflash-runner-launch-v1",
        "pid": os.getpid(),
        "session_id": os.getsid(0),
        "process_group_id": os.getpgrp(),
        "started_at_utc": utc_now(),
        "runner_script_sha256": source_sha256,
        "config_sha256": config_sha256,
        "deployment_provenance_path": str(DEPLOYMENT_PROVENANCE_PATH),
        "deployment_provenance_sha256": deployment_provenance_sha256,
        "scientific_label": SCIENTIFIC_LABEL,
        "previous_state_sha256": previous_state_sha256,
    }
    launch_file = LAUNCH_DIR / f"launch-{time.time_ns()}-pid-{os.getpid()}.json"
    atomic_create_json(launch_file, launch)
    pointer = {
        **launch,
        "launch_record_path": str(launch_file),
        "launch_record_sha256": file_sha256(launch_file),
    }
    atomic_write_json(PID_PATH, pointer)
    pointer["runner_pid_pointer_sha256"] = file_sha256(PID_PATH)
    return pointer


def completed_tier_results() -> dict[str, Any]:
    results: dict[str, Any] = {}
    for tier in TIERS:
        if verify_tier_manifest(tier):
            audit = read_json(audit_path(tier))
            results[str(tier)] = {
                "passed": audit["passed"],
                "score": audit["score"],
                "individual_constraints_true": audit["individual_constraints_true"],
                "individual_constraints_total": audit["individual_constraints_total"],
                "artifact_sha256": audit["result_sha256"],
                "manifest_sha256": file_sha256(manifest_path(tier)),
            }
    return results


async def async_main() -> int:
    global STATE
    os.chmod(RUN_DIR, 0o700)
    tiers = load_frozen_rows()
    validate_predeploy_artifacts(tiers)
    deployment_provenance = load_deployment_provenance()
    deployment_provenance_sha256 = file_sha256(DEPLOYMENT_PROVENANCE_PATH)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(OUTPUT_DIR, 0o700)
    lock_fd = acquire_runner_lock()
    _keep_lock_open = lock_fd
    config = ensure_config(
        tiers, deployment_provenance, deployment_provenance_sha256
    )
    config_sha256 = file_sha256(CONFIG_PATH)
    source_sha256 = config["runner_script_sha256"]
    previous_state_sha256 = validate_previous_state(config_sha256, source_sha256)
    initial_preflight = endpoint_preflight()
    if file_sha256(DEPLOYMENT_PROVENANCE_PATH) != deployment_provenance_sha256:
        raise RuntimeError("Deployment provenance changed during endpoint preflight")
    launch = write_launch_records(
        config_sha256,
        source_sha256,
        previous_state_sha256,
        deployment_provenance_sha256,
    )
    existing_counts = {
        str(tier): len(prepare_tier_state(tier, tiers[tier])) for tier in TIERS
    }
    STATE = {
        "schema": "w4a16-sharedscale-dflash-frozen-jfbench-state-v1",
        "scientific_label": SCIENTIFIC_LABEL,
        "started_at_utc": utc_now(),
        "status": "active",
        "stage": "initialized",
        "current_tier": None,
        "active_indices": [],
        "tier_selected_counts": existing_counts,
        "tier_results": completed_tier_results(),
        "exclusive_endpoint_checks": [{"tier": "initial", **initial_preflight}],
        "last_error": None,
        "runner_script_sha256": source_sha256,
        "config_sha256": config_sha256,
        "deployment_provenance_path": str(DEPLOYMENT_PROVENANCE_PATH),
        "deployment_provenance_sha256": deployment_provenance_sha256,
        "runner_pid_record_path": launch["launch_record_path"],
        "runner_pid_record_sha256": launch["launch_record_sha256"],
        "runner_pid_pointer_sha256": launch["runner_pid_pointer_sha256"],
        "previous_state_sha256": previous_state_sha256,
    }
    set_state()
    jf_llm.N_PARALLEL_REQUEST = ROWS_PER_TIER
    try:
        for tier in TIERS:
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
                f"score={audit['score_percent']:.3f}% "
                f"sha256={audit['result_sha256']}",
                flush=True,
            )
        set_state(
            status="complete",
            stage="complete",
            current_tier=None,
            completed_at_utc=utc_now(),
        )
        print("W4A16_SHAREDSCALE_DFLASH_FROZEN_JFBENCH_COMPLETE", flush=True)
        return 0
    except Exception as exc:
        set_state(
            status="failed",
            stage="failed",
            last_error={"type": type(exc).__name__, "message": str(exc)},
            failed_at_utc=utc_now(),
        )
        print(
            f"W4A16_SHAREDSCALE_DFLASH_FROZEN_JFBENCH_FAILED {type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise
    finally:
        _ = _keep_lock_open


def local_validate() -> int:
    tiers = load_frozen_rows()
    config = validate_predeploy_artifacts(tiers)
    if not SERVE_PATH.is_file() or file_sha256(SERVE_PATH) != EXPECTED_SERVE_SHA256:
        raise RuntimeError("Expected corrected serve.py is missing or hash-mismatched")
    if config["generation_contract"]["parameters"] != REQUEST_PARAMETERS:
        raise RuntimeError("Local request parameter validation failed")
    if [len(tiers[tier]) for tier in TIERS] != [200, 200, 200, 200]:
        raise RuntimeError("Local frozen tier validation failed")
    print(
        json.dumps(
            {
                "status": "local_validation_passed",
                "validation_scope": "predeployment_static_zero_network",
                "scientific_label": SCIENTIFIC_LABEL,
                "runner_script_sha256": file_sha256(Path(__file__).resolve()),
                "predeploy_config_sha256": file_sha256(PREDEPLOY_CONFIG_PATH),
                "deployment_provenance_template_sha256": file_sha256(
                    DEPLOYMENT_PROVENANCE_TEMPLATE_PATH
                ),
                "deployment_provenance_required_before_launch": True,
                "deployment_provenance_present": DEPLOYMENT_PROVENANCE_PATH.exists(),
                "frozen_sha256": file_sha256(FROZEN_PATH),
                "tier_counts": {str(tier): len(tiers[tier]) for tier in TIERS},
                "target_model": MODEL,
                "model_short": MODEL_SHORT,
                "max_concurrency": MAX_CONCURRENCY,
                "max_attempts": MAX_ATTEMPTS,
                "target_timeout_seconds": TARGET_TIMEOUT_SECONDS,
                "judge_model": JUDGE_MODEL,
                "judge_reasoning_effort": "medium",
                "expected_serve_sha256": EXPECTED_SERVE_SHA256,
                "expected_branch_commit": EXPECTED_BRANCH_COMMIT,
                "required_gpu": EXPECTED_GPU_CONFIG,
                "required_serving_flags": REQUIRED_SERVING_FLAGS,
                "required_disabled_environment_variables": (
                    REQUIRED_DISABLED_ENVIRONMENT
                ),
            },
            sort_keys=True,
        )
    )
    return 0


def main() -> int:
    if sys.argv[1:] == ["--validate-local"]:
        return local_validate()
    if sys.argv[1:]:
        raise SystemExit("Only supported option is --validate-local")
    return asyncio.run(async_main())


if __name__ == "__main__":
    raise SystemExit(main())
