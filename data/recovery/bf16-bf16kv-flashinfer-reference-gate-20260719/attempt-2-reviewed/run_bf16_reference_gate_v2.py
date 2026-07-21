#!/usr/bin/env python3
"""Reviewed v2 wrapper for the sealed BF16 reference-gate implementation.

The v1 implementation is hash-bound and reused rather than copied.  This
revision makes a negative gate decision an externally visible rejection,
forbids tool transitions under ``tool_choice=none``, and adds concrete local
tamper-evidence: read-only evidence, a write-once external anchor, and a
standalone live-seal verifier.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
from typing import Any


sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
BASE_PATH = ROOT.parent / "run_bf16_reference_gate.py"
BASE_SHA256 = "1b3cc1d5a67a8eb4e28691edcf896eba82c9f0904775a4065114182cd1de9669"


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if _sha_file(BASE_PATH) != BASE_SHA256:
    raise RuntimeError("hash-bound v1 gate implementation changed")
spec = importlib.util.spec_from_file_location("bf16_reference_gate_v1_bound", BASE_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError("could not load hash-bound v1 gate implementation")
base = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = base
spec.loader.exec_module(base)

# All inherited path and runner-hash lookups must bind to this reviewed attempt.
base.ROOT = ROOT
base.__file__ = str(Path(__file__).resolve())
base.SCHEMA = "bf16-bf16kv-flashinfer-reference-gate-v2-reviewed"

_v1_verify_bindings = base.verify_bindings
_v1_request_contract = base.request_contract
_v1_extract_and_analyze = base.extract_and_analyze
_v1_run_self_tests = base.run_self_tests
_v1_evaluate_gate = base.evaluate_gate
_v1_atomic_write = base.atomic_write
_v1_run_live = base.run_live


class GateRejected(base.GateError):
    """The 50 calls completed and were sealed, but the proceed gate rejected."""


def verify_bindings_v2() -> dict[str, Any]:
    result = _v1_verify_bindings()
    actual = _sha_file(BASE_PATH)
    if actual != BASE_SHA256:
        raise base.GateError("hash-bound v1 implementation changed")
    result["reviewed_v2_base"] = {"path": str(BASE_PATH), "sha256": actual}
    return result


def request_contract_v2() -> dict[str, Any]:
    result = _v1_request_contract()
    result["schema"] = "bf16-reference-gate-request-v2-reviewed"
    result["parser_comparison"]["tool_marker"] = (
        "any exact tool-start marker anywhere in effective decoded output is "
        "forbidden and gate-rejecting because tool_choice=none"
    )
    result["proceed_gate"]["complete_response"] = (
        "50/50 finish_reason=stop, think_end transition (never tool_start), "
        "and non-whitespace final content"
    )
    result["proceed_gate"]["rejection_semantics"] = (
        "gate.proceed=false writes REJECTION/_REJECTED, exports no judge bundle, "
        "and exits nonzero"
    )
    result["evidence_sealing"] = {
        "local_guarantee": "tamper-evident, not cryptographically immutable",
        "live_files_mode": "0444 after seal",
        "live_directories_mode": "0555 after seal",
        "external_anchor": "LIVE_ANCHOR.json outside live-run, O_EXCL create, mode 0444",
        "standalone_verifier": "--verify-seal checks file set, hashes, modes, seal, anchor, and outcome semantics",
        "true_immutability_requirement": (
            "copy the printed LIVE_ANCHOR.json SHA256 to an independent append-only "
            "or remote system; a local owner can always chmod and rewrite local files"
        ),
    }
    return result


def extract_and_analyze_v2(
    response: dict[str, Any], model: str, prompt_ids: list[int], tokenizer: Any
) -> dict[str, Any]:
    result = _v1_extract_and_analyze(response, model, prompt_ids, tokenizer)
    if base.MARKERS["tool_start"] in result["stop_trim"]["effective_text"]:
        result["classification"] = "forbidden_tool_marker"
    return result


def evaluate_gate_v2(cases: list[dict[str, Any]]) -> dict[str, Any]:
    result = _v1_evaluate_gate(cases)
    forbidden = sum(case["classification"] == "forbidden_tool_marker" for case in cases)
    result["classification_counts"]["forbidden_tool_marker"] = forbidden
    result["evidence_checks"]["zero_forbidden_tool_marker"] = forbidden == 0
    result["completion_checks"].pop("all_have_reasoning_transition", None)
    result["completion_checks"]["all_have_think_end_transition"] = all(
        case["transition"] == "think_end" for case in cases
    )
    evidence_pass = all(result["evidence_checks"].values()) and all(
        result["canary_checks"].values()
    )
    completion_pass = all(result["completion_checks"].values())
    if not evidence_pass:
        decision = "DO_NOT_PROCEED_EVIDENCE_INVALID_OR_INCONCLUSIVE"
    elif not completion_pass:
        decision = "DO_NOT_PROCEED_BF16_OUTPUT_INCOMPLETE"
    else:
        decision = "PROCEED_TO_OFFICIAL_800_JFBENCH"
    result["decision"] = decision
    result["proceed"] = decision.startswith("PROCEED_")
    result["policy_note"] = (
        "Every integrity and complete-response condition must pass; tool_start is "
        "forbidden under tool_choice=none."
    )
    return result


def run_self_tests_v2(tokenizer: Any) -> dict[str, Any]:
    result = _v1_run_self_tests(tokenizer)
    tool_results = []
    for name, raw in (
        ("tool-marker-only-transition", "reason" + base.MARKERS["tool_start"]),
        (
            "tool-marker-before-think-end",
            "reason" + base.MARKERS["tool_start"] + "toolish</think>answer",
        ),
        (
            "tool-marker-after-think-end",
            "reason</think>answer" + base.MARKERS["tool_start"] + "toolish",
        ),
    ):
        canonical = tokenizer.decode(tokenizer.encode(raw, add_special_tokens=False))
        split = base.independent_kimi_split(canonical)
        response, prompt_ids = base.fixture_response(
            tokenizer,
            raw,
            content=split["content"],
            reasoning=split["reasoning_content"],
        )
        analyzed = extract_and_analyze_v2(
            response, "fixture-model", prompt_ids, tokenizer
        )
        if analyzed["classification"] != "forbidden_tool_marker":
            raise base.GateError(f"{name} fixture was not rejected")
        tool_results.append(
            {"name": name, "classification": analyzed["classification"]}
        )

    synthetic = []
    for item in base.panel_contract()["cases"]:
        synthetic.append(
            {
                "key": item["key"],
                "request_sha256": item["key"],
                "prompt_token_ids_sha256": item["key"],
                "finish_reason": "stop",
                "classification": "healthy_exact",
                "transition": "think_end",
                "content_nonempty": True,
            }
        )
    by_key = {item["key"]: item for item in synthetic}
    for canary in base.CANARIES:
        source = by_key[canary.duplicate_of or ""]
        duplicate = by_key[canary.key]
        duplicate["request_sha256"] = source["request_sha256"]
        duplicate["prompt_token_ids_sha256"] = source[
            "prompt_token_ids_sha256"
        ]
    synthetic[0].update(
        {
            "classification": "forbidden_tool_marker",
            "transition": "tool_start",
            "content_nonempty": True,
        }
    )
    policy = evaluate_gate_v2(synthetic)
    if policy["proceed"] or policy["decision"] != (
        "DO_NOT_PROCEED_EVIDENCE_INVALID_OR_INCONCLUSIVE"
    ):
        raise base.GateError("tool-transition gate policy did not fail closed")
    result["tests"].extend(
        [
            *tool_results,
            {
                "name": "tool-transition-gate-policy",
                "decision": policy["decision"],
            },
        ]
    )
    return result


_pending_judge_bytes: bytes | None = None


def atomic_write_v2(path: Path, data: bytes) -> None:
    global _pending_judge_bytes
    if path == ROOT / "live-run" / "JUDGE_INPUTS.jsonl":
        if _pending_judge_bytes is not None:
            raise base.GateError("judge-input export was buffered more than once")
        _pending_judge_bytes = data
        return
    _v1_atomic_write(path, data)


def _create_anchor(
    run_dir: Path, seal_path: Path, seal: dict[str, Any]
) -> tuple[dict[str, Any], str]:
    anchor_path = ROOT / "LIVE_ANCHOR.json"
    payload = {
        "schema": "bf16-reference-gate-external-anchor-v1",
        "created_at_utc": base.utc_now(),
        "live_run_relative_path": run_dir.relative_to(ROOT).as_posix(),
        "outcome": seal["status"],
        "runner_sha256": seal["runner_sha256"],
        "manifest_sha256": seal["manifest_sha256"],
        "seal_file": seal_path.name,
        "seal_sha256": _sha_file(seal_path),
        "local_guarantee": "tamper-evident-only",
        "immutability_instruction": (
            "Copy this file's printed SHA256 to an independent append-only or "
            "remote system; local read-only permissions are not true immutability."
        ),
    }
    data = base.canonical_json_bytes(payload)
    anchor_sha256 = base.sha_bytes(data)
    descriptor = os.open(anchor_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            anchor_path.unlink()
        raise
    os.chmod(anchor_path, 0o444)
    return payload, anchor_sha256


def _make_live_evidence_read_only(run_dir: Path) -> None:
    paths = sorted(run_dir.rglob("*"), key=lambda path: len(path.parts), reverse=True)
    for path in paths:
        if path.is_symlink():
            raise base.GateError(f"live evidence contains symlink: {path}")
        os.chmod(path, 0o555 if path.is_dir() else 0o444)
    os.chmod(run_dir, 0o555)


def _clear_partial_outcome_for_failure(run_dir: Path) -> None:
    """Rollback only derived outcome files before the final failure seal.

    Per-case request/response evidence is never removed.  This makes inherited
    exception handling safe if success/rejection finalization fails after a
    judge bundle or outcome file has been derived but before the external
    anchor is committed.
    """
    with contextlib.suppress(FileNotFoundError):
        os.chmod(run_dir, 0o700)
    for path in run_dir.rglob("*"):
        if path.is_symlink():
            raise base.GateError(f"cannot failure-seal symlinked evidence: {path}")
        os.chmod(path, 0o700 if path.is_dir() else 0o600)
    for name in (
        "JUDGE_INPUTS.jsonl",
        "RESULT.json",
        "REJECTION.json",
        "FAILURE.json",
        "SHA256SUMS",
        "_COMPLETE.json",
        "_REJECTED.json",
        "_FAILED.json",
    ):
        with contextlib.suppress(FileNotFoundError):
            (run_dir / name).unlink()
    anchor = ROOT / "LIVE_ANCHOR.json"
    if anchor.exists():
        if anchor.is_symlink():
            raise base.GateError("partial external anchor is a symlink")
        os.chmod(anchor, 0o600)
        anchor.unlink()


def _seal_outcome(
    run_dir: Path,
    result: dict[str, Any],
    *,
    result_name: str,
    seal_name: str,
    status: str,
    success: bool,
    gate_proceed: bool,
    judge_inputs_exported: bool,
) -> tuple[dict[str, Any], Path]:
    base.atomic_json(run_dir / result_name, result)
    excluded = {
        "SHA256SUMS",
        "_COMPLETE.json",
        "_FAILED.json",
        "_REJECTED.json",
    }
    files = sorted(
        path
        for path in run_dir.rglob("*")
        if path.is_file() and path not in {run_dir / name for name in excluded}
    )
    entries = {
        path.relative_to(run_dir).as_posix(): _sha_file(path) for path in files
    }
    _v1_atomic_write(run_dir / "SHA256SUMS", base.expected_manifest(entries))
    seal = {
        "schema": "bf16-reference-gate-live-seal-v2",
        "status": status,
        "runner_sha256": result["runner_sha256"],
        "chat_calls_started": result["chat_calls_started"],
        "chat_calls_completed": result["chat_calls_completed"],
        "manifest_sha256": _sha_file(run_dir / "SHA256SUMS"),
        "manifested_file_count": len(entries),
        "success": success,
        "gate_proceed": gate_proceed,
        "judge_inputs_exported": judge_inputs_exported,
        "cli_exit_nonzero_required": not success,
    }
    path = run_dir / seal_name
    base.atomic_json(path, seal)
    return seal, path


def _seal_rejection(run_dir: Path, result: dict[str, Any]) -> tuple[dict[str, Any], Path]:
    result["status"] = "rejected"
    result["judge_inputs_exported"] = False
    return _seal_outcome(
        run_dir,
        result,
        result_name="REJECTION.json",
        seal_name="_REJECTED.json",
        status="rejected-complete-evidence",
        success=False,
        gate_proceed=False,
        judge_inputs_exported=False,
    )


def seal_run_v2(
    run_dir: Path, result: dict[str, Any], *, success: bool
) -> dict[str, Any]:
    global _pending_judge_bytes
    proceed = bool((result.get("gate") or {}).get("proceed"))
    if success and proceed:
        if _pending_judge_bytes is None:
            raise base.GateError("proceeding run has no buffered judge-input export")
        _v1_atomic_write(run_dir / "JUDGE_INPUTS.jsonl", _pending_judge_bytes)
        _pending_judge_bytes = None
        result["judge_inputs_exported"] = True
        seal, seal_path = _seal_outcome(
            run_dir,
            result,
            result_name="RESULT.json",
            seal_name="_COMPLETE.json",
            status="complete",
            success=True,
            gate_proceed=True,
            judge_inputs_exported=True,
        )
    elif success:
        _pending_judge_bytes = None
        if (run_dir / "JUDGE_INPUTS.jsonl").exists():
            raise base.GateError("rejected run unexpectedly exported judge inputs")
        seal, seal_path = _seal_rejection(run_dir, result)
    else:
        _pending_judge_bytes = None
        _clear_partial_outcome_for_failure(run_dir)
        seal, seal_path = _seal_outcome(
            run_dir,
            result,
            result_name="FAILURE.json",
            seal_name="_FAILED.json",
            status="failed-sealed",
            success=False,
            gate_proceed=False,
            judge_inputs_exported=False,
        )
    # Read-only conversion occurs before the external anchor.  The anchor is
    # the commit point and no filesystem mutation follows it.
    _make_live_evidence_read_only(run_dir)
    _anchor, anchor_sha256 = _create_anchor(run_dir, seal_path, seal)
    # This field is returned/printed by the CLI.  It is intentionally not
    # written back into the already-sealed outcome file.
    seal["external_anchor_sha256"] = anchor_sha256
    return seal


def run_live_v2(
    endpoint: str, model: str, timeout: float, reviewed_sha: str
) -> dict[str, Any]:
    if (ROOT / "LIVE_ANCHOR.json").exists():
        raise base.GateError("refusing to overwrite external LIVE_ANCHOR.json")
    outcome = _v1_run_live(endpoint, model, timeout, reviewed_sha)
    if not outcome["result"]["gate"]["proceed"]:
        raise GateRejected(
            "50-call evidence completed and was sealed, but gate.proceed=false; "
            "no judge-input bundle was exported; LIVE_ANCHOR.json SHA256="
            f"{_sha_file(ROOT / 'LIVE_ANCHOR.json')}"
        )
    return outcome


def _parse_manifest(path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        parts = line.split("  ", 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise base.GateError(f"invalid manifest line {line_number}")
        digest, name = parts
        try:
            int(digest, 16)
        except ValueError as error:
            raise base.GateError(f"non-hex manifest digest at line {line_number}") from error
        candidate = Path(name)
        if candidate.is_absolute() or ".." in candidate.parts or name in entries:
            raise base.GateError(f"unsafe/duplicate manifest path: {name}")
        entries[name] = digest
    if not entries:
        raise base.GateError("empty live manifest")
    return entries


def verify_live_seal() -> dict[str, Any]:
    base.verify_offline_seal()
    run_dir = ROOT / "live-run"
    anchor_path = ROOT / "LIVE_ANCHOR.json"
    if (
        not run_dir.is_dir()
        or run_dir.is_symlink()
        or not anchor_path.is_file()
        or anchor_path.is_symlink()
    ):
        raise base.GateError("live-run or external anchor is missing/unsafe")
    seal_names = [
        name
        for name in ("_COMPLETE.json", "_REJECTED.json", "_FAILED.json")
        if (run_dir / name).is_file()
    ]
    if len(seal_names) != 1:
        raise base.GateError(f"expected exactly one outcome seal, got {seal_names}")
    seal_path = run_dir / seal_names[0]
    seal = base.read_json(seal_path)
    anchor = base.read_json(anchor_path)
    manifest_path = run_dir / "SHA256SUMS"
    entries = _parse_manifest(manifest_path)
    excluded = {"SHA256SUMS", "_COMPLETE.json", "_REJECTED.json", "_FAILED.json"}
    actual_files = {
        path.relative_to(run_dir).as_posix()
        for path in run_dir.rglob("*")
        if path.is_file() and path not in {run_dir / name for name in excluded}
    }
    symlinks = [
        path.relative_to(run_dir).as_posix()
        for path in run_dir.rglob("*")
        if path.is_symlink()
    ]
    if symlinks or actual_files != set(entries):
        raise base.GateError(
            f"live file-set mismatch: symlinks={symlinks}, actual={sorted(actual_files)}, "
            f"manifest={sorted(entries)}"
        )
    for name, expected in entries.items():
        if _sha_file(run_dir / name) != expected:
            raise base.GateError(f"live evidence hash mismatch: {name}")
    manifest_sha = _sha_file(manifest_path)
    if (
        seal.get("manifest_sha256") != manifest_sha
        or seal.get("manifested_file_count") != len(entries)
        or seal.get("runner_sha256") != _sha_file(Path(__file__).resolve())
        or anchor.get("manifest_sha256") != manifest_sha
        or anchor.get("seal_file") != seal_path.name
        or anchor.get("seal_sha256") != _sha_file(seal_path)
        or anchor.get("runner_sha256") != seal.get("runner_sha256")
        or anchor.get("live_run_relative_path") != "live-run"
        or anchor.get("outcome") != seal.get("status")
    ):
        raise base.GateError("seal/anchor semantic binding mismatch")
    for path in [run_dir, *run_dir.rglob("*")]:
        expected_mode = 0o555 if path.is_dir() else 0o444
        if stat.S_IMODE(path.stat().st_mode) != expected_mode:
            raise base.GateError(f"live evidence mode mismatch: {path}")
    if stat.S_IMODE(anchor_path.stat().st_mode) != 0o444:
        raise base.GateError("external anchor is not mode 0444")

    judge_exists = (run_dir / "JUDGE_INPUTS.jsonl").is_file()
    if seal_path.name == "_COMPLETE.json":
        result = base.read_json(run_dir / "RESULT.json")
        if (
            not seal.get("success")
            or not result.get("gate", {}).get("proceed")
            or not result.get("judge_inputs_exported")
            or result.get("chat_calls_started") != base.EXPECTED_CALLS
            or result.get("chat_calls_completed") != base.EXPECTED_CALLS
            or len(result.get("cases") or []) != base.EXPECTED_CALLS
            or result.get("judge_input_count") != base.EXPECTED_CALLS
            or not judge_exists
        ):
            raise base.GateError("success outcome semantics mismatch")
        judge_path = run_dir / "JUDGE_INPUTS.jsonl"
        if (
            _sha_file(judge_path) != result.get("judge_inputs_sha256")
            or len(judge_path.read_bytes().splitlines()) != result.get("judge_input_count")
        ):
            raise base.GateError("judge-input export binding mismatch")
    elif seal_path.name == "_REJECTED.json":
        result = base.read_json(run_dir / "REJECTION.json")
        if (
            seal.get("success")
            or result.get("gate", {}).get("proceed")
            or result.get("judge_inputs_exported") is not False
            or result.get("chat_calls_started") != base.EXPECTED_CALLS
            or result.get("chat_calls_completed") != base.EXPECTED_CALLS
            or len(result.get("cases") or []) != base.EXPECTED_CALLS
            or result.get("judge_input_count") != base.EXPECTED_CALLS
            or judge_exists
        ):
            raise base.GateError("rejection outcome semantics mismatch")
    else:
        failure = base.read_json(run_dir / "FAILURE.json")
        if seal.get("success") or failure.get("status") != "failed" or judge_exists:
            raise base.GateError("failed outcome semantics mismatch")
        result = failure
    if (
        seal.get("chat_calls_started") != result.get("chat_calls_started")
        or seal.get("chat_calls_completed") != result.get("chat_calls_completed")
        or not base.exact_int(result.get("chat_calls_started"))
        or not base.exact_int(result.get("chat_calls_completed"))
        or result["chat_calls_started"] < result["chat_calls_completed"]
        or result["chat_calls_started"] > base.EXPECTED_CALLS
    ):
        raise base.GateError("seal/result call-count binding mismatch")
    if seal_path.name != "_FAILED.json":
        cases = result["cases"]
        if (
            [case.get("ordinal") for case in cases]
            != list(range(1, base.EXPECTED_CALLS + 1))
            or len({case.get("key") for case in cases}) != base.EXPECTED_CALLS
        ):
            raise base.GateError("completed outcome case identity/order mismatch")
    return {
        "status": "verified-local-tamper-evidence",
        "outcome": seal.get("status"),
        "manifest_sha256": manifest_sha,
        "seal_sha256": _sha_file(seal_path),
        "external_anchor_sha256": _sha_file(anchor_path),
        "file_count": len(entries),
        "local_files_read_only": True,
        "cryptographically_immutable": False,
        "required_external_action": anchor["immutability_instruction"],
        "network_calls": 0,
    }


# Patch the inherited implementation only after retaining exact v1 references.
base.verify_bindings = verify_bindings_v2
base.request_contract = request_contract_v2
base.extract_and_analyze = extract_and_analyze_v2
base.evaluate_gate = evaluate_gate_v2
base.run_self_tests = run_self_tests_v2
base.atomic_write = atomic_write_v2
base.seal_run = seal_run_v2
base.run_live = run_live_v2


def main() -> int:
    if "--verify-seal" not in sys.argv[1:]:
        return base.main()
    if sys.argv[1:] != ["--verify-seal"]:
        print("ERROR: --verify-seal accepts no other arguments", file=sys.stderr)
        return 1
    try:
        with base.sockets_forbidden():
            result = verify_live_seal()
        print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
        return 0
    except BaseException as error:
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
