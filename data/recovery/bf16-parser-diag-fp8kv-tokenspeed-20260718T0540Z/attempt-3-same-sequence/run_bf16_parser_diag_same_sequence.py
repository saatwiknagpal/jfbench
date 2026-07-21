#!/usr/bin/env python3
"""Attempt 3: same-generation BF16 Kimi parser-boundary diagnostic.

Each of the eight frozen panel prompts makes exactly one serial, non-streaming
``/v1/chat/completions`` request.  The same response contains both the parsed
OpenAI message channels and the unchanged scheduler metadata from which exact
output token IDs are recovered.  Exact IDs are decoded jointly with the pinned
BF16 tokenizer; this runner never calls tokenize/detokenize endpoints and never
reconstructs text by concatenating per-token strings.

Offline modes open no sockets.  Live mode requires an endpoint, a reviewed
runner SHA256, and a matching offline completion seal.  There are no retries,
no readiness request, no stage 2, and no max-token fallback.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime as dt
import fcntl
import hashlib
import http.client
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import ssl
import sys
import tempfile
import traceback
from typing import Any
from typing import Iterable
import urllib.parse

import zstandard


SCHEMA = "bf16-parser-boundary-diagnostic-v4-same-sequence"
MODEL = "SakanaAI/Namazu-BF16"
SGLANG_COMMIT = "d01bd99bf2d8aadb1b7f8c76ed6ca534337cb6c3"
ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
ATTEMPT_2 = PARENT / "attempt-2-local-tokenizer"
ASSETS = ATTEMPT_2 / "assets"
FROZEN = Path(
    "/home/ec2-user/code/namazu_quality/jfbench/data/"
    "jfbench_frozen_v3_seed42/test.jsonl.zst"
)
FROZEN_SHA256 = "fa28dca73559e5920774c51b448cb2313456e35890a43e4b243c869ce877967b"

MAX_TOKENS = 4096
TEMPERATURE = 0.6
TOP_P = 0.95
SEED = 42
EXPECTED_CALLS = 8
MARKERS = {
    "think_start": "<think>",
    "think_end": "</think>",
    "tool_start": "<|tool_calls_section_begin|>",
}

ATTEMPT_2_BINDINGS = {
    "ASSET_SHA256SUMS": "d3044a0e10b0794ad0a500c5c100232ff95a6d53441819963e7d38a344c2a1e9",
    "LOCAL_TOKENIZATION.SHA256SUM": "1b09fdb25e27b72e588b1e6485b4a1e2ba4a7082fd3c9e85ff6f38860e218da4",
    "LOCAL_TOKENIZATION.json": "33f8698146dc2e2d407eb87a1034bf92d357ecb656ef01f73332684a4850552e",
    "_LOCAL_TOKENIZATION_COMPLETE.json": "bf4d82b95cbb1d6ceb57d8cebbf941788e266a16fbb5270cd6046979ff96155d",
    "RUNNER_SHA256SUMS": "db138e8967f597f7be18409e6825b5232e65e2b1fdd7855d6fd95c48eaf31f8e",
    "run_bf16_parser_diag_local_tokenizer.py": (
        "53553d1d6f20c15c26320ce433ff4aaf44b76caa3ab655e3463f6581a0a0b566"
    ),
}
ASSET_SHA256 = {
    "chat_template.jinja": "c0e89eeb4886b9538b4f96d3e27e773c80d723bf4e4a6378d402cc6c905fa402",
    "tiktoken.model": "b6c497a7469b33ced9c38afb1ad6e47f03f5e5dc05f15930799210ec050c5103",
    "tokenization_kimi.py": "2ab1ffb6f5c4380758bd8d9752ff1041c09024182676a4311528fbdf92fb9599",
    "tokenizer_config.json": "3568e0050b222606e3986bee096f73b8513f5d33632d686c20b88bf1c64219d8",
    "tool_declaration_ts.py": "97e09ed262f1cd38f87584eaa46c5d4d5b3c9725dd299b21642f389040794ebc",
}
DEPENDENCY_VERSIONS = {
    "jinja2": "3.1.6",
    "tiktoken": "0.12.0",
    "tokenizers": "0.22.1",
    "transformers": "4.57.1",
}
PANEL_TOKENIZATION_SHA256 = (
    "305866a87963f2aee0f8ec66869f9fba90cc4abcbdbe0ec0f6b7f23b871de9a0"
)
SOURCE_ROOT = Path("/home/ec2-user/code/sakana/.worktrees/sglang-namazu-v3/python/sglang")
SOURCE_SHA256 = {
    "srt/entrypoints/openai/protocol.py": (
        "4f4e9714c27509b845f0389528c431ff296de9cfec796fcf91b6e4e77f00a7bc"
    ),
    "srt/entrypoints/openai/serving_chat.py": (
        "3217a5a23dd0388c9506b80f343c584a9261210c0e0571f7071d6f7e3ee58278"
    ),
    "srt/managers/scheduler_components/output_streamer.py": (
        "506d635f40bc84b45daa816a12ac6466d40d1a16bef49a5c9c74d50140454b4b"
    ),
    "srt/managers/tokenizer_manager.py": (
        "f7b0f64fc2f46dd0339e3e26f9481ac4b0fdb0ad31d501d925d8cada2bac9da2"
    ),
    "srt/managers/detokenizer_manager.py": (
        "410320a5e8ebfe0f2a8f4b17cdc9d7fae78554d23c9c86b44b316a9a24a932ce"
    ),
    "srt/parser/reasoning_parser.py": (
        "6e2518a9952af1cf96469d213b800f37363e5c7522e05dcfee625f4f1abad76f"
    ),
}


@dataclasses.dataclass(frozen=True)
class PanelCase:
    key: str
    n: int
    index: int
    physical_line: int
    role: str
    prompt_sha256: str


PANEL = (
    PanelCase("n2-index041", 2, 41, 242, "anomaly", "fe0d90bf85aabc94a17a6f72d425609d94301743583fab7a07f6c31a7278fb78"),
    PanelCase("n2-index065", 2, 65, 266, "anomaly", "dd6f95e737fbaf62b6ffa38aa53dd9aa7684d960b4539b9e067329b483f46184"),
    PanelCase("n4-index054", 4, 54, 455, "anomaly", "86e47f34fa8dac38ce91cb99b37e90ede02330cb5640a6e54c600a48da340bde"),
    PanelCase("n4-index197", 4, 197, 598, "anomaly", "767ee28b59f6f32a5fabe9837bebf95008ecf773fc269a7ff54182a80bba6cf7"),
    PanelCase("n8-index134", 8, 134, 735, "anomaly", "d4df38fcd846b91403776f4c684841fcae50abbe1da403c250b0386b098c63e2"),
    PanelCase("n8-index173", 8, 173, 774, "anomaly", "204f4cf3a909094519f02ac55c8231b9025fda799ad42d59021342680ec8daa1"),
    PanelCase("n2-index120", 2, 120, 321, "control", "f625932c2d21e9d81d0acd2dc729de69be0d7c760908083d4fb541ec6f1be387"),
    PanelCase("n8-index137", 8, 137, 738, "control", "f18bfa07ea3024825604ec9729740f51c1e7ea16b38f1238cc4ff56a011d8b36"),
)


class DiagnosticError(RuntimeError):
    pass


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode()


def sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.chmod(0o700)


def atomic_write(path: Path, data: bytes) -> None:
    ensure_dir(path.parent)
    descriptor, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
        path.chmod(0o600)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temp_name)


def atomic_json(path: Path, value: Any) -> None:
    atomic_write(path, canonical_json_bytes(value))


def read_json(path: Path) -> Any:
    with path.open("rb") as handle:
        return json.load(handle)


def exact_int(value: Any) -> bool:
    return type(value) is int


def verify_file(path: Path, expected: str, label: str) -> str:
    if not path.is_file() or path.is_symlink():
        raise DiagnosticError(f"{label} is missing or unsafe")
    actual = sha_file(path)
    if actual != expected:
        raise DiagnosticError(f"{label} SHA256 mismatch: {actual}")
    return actual


def verify_manifest_bytes(actual: bytes, entries: dict[str, str], label: str) -> None:
    expected = "".join(
        f"{digest}  {name}\n" for name, digest in entries.items()
    ).encode()
    if actual != expected:
        raise DiagnosticError(f"{label} manifest bytes mismatch")


def verify_bindings() -> dict[str, Any]:
    attempt_2 = {
        name: verify_file(ATTEMPT_2 / name, expected, f"attempt-2/{name}")
        for name, expected in ATTEMPT_2_BINDINGS.items()
    }
    verify_manifest_bytes(
        (ATTEMPT_2 / "ASSET_SHA256SUMS").read_bytes(),
        {f"assets/{name}": digest for name, digest in ASSET_SHA256.items()},
        "attempt-2 asset",
    )
    asset_files = {
        path.relative_to(ASSETS).as_posix()
        for path in ASSETS.rglob("*")
        if path.is_file() and not path.name.endswith((".pyc", ".pyo"))
    }
    if asset_files != set(ASSET_SHA256):
        raise DiagnosticError(f"attempt-2 asset file set changed: {sorted(asset_files)}")
    assets = {
        name: verify_file(ASSETS / name, expected, f"attempt-2/assets/{name}")
        for name, expected in ASSET_SHA256.items()
    }
    if (ATTEMPT_2 / "LOCAL_TOKENIZATION.SHA256SUM").read_bytes() != (
        f"{ATTEMPT_2_BINDINGS['LOCAL_TOKENIZATION.json']}  LOCAL_TOKENIZATION.json\n"
    ).encode():
        raise DiagnosticError("attempt-2 local-tokenization manifest bytes changed")
    seal = read_json(ATTEMPT_2 / "_LOCAL_TOKENIZATION_COMPLETE.json")
    if (
        seal.get("status") != "complete-offline-before-network"
        or seal.get("payload_sha256") != ATTEMPT_2_BINDINGS["LOCAL_TOKENIZATION.json"]
        or seal.get("manifest_sha256")
        != ATTEMPT_2_BINDINGS["LOCAL_TOKENIZATION.SHA256SUM"]
        or seal.get("runner_sha256")
        != ATTEMPT_2_BINDINGS["run_bf16_parser_diag_local_tokenizer.py"]
        or seal.get("panel_tokenization_records_sha256")
        != PANEL_TOKENIZATION_SHA256
        or seal.get("network_calls") != 0
    ):
        raise DiagnosticError("attempt-2 local-tokenization seal semantics changed")
    sources = {
        name: verify_file(SOURCE_ROOT / name, expected, f"source/{name}")
        for name, expected in SOURCE_SHA256.items()
    }
    return {
        "attempt_2_root": str(ATTEMPT_2),
        "attempt_2_files": attempt_2,
        "tokenizer_assets": assets,
        "source_root": str(SOURCE_ROOT),
        "source_files": sources,
        "sglang_commit": SGLANG_COMMIT,
    }


def load_tokenizer() -> tuple[Any, dict[str, Any]]:
    versions = {name: importlib.metadata.version(name) for name in DEPENDENCY_VERSIONS}
    if versions != DEPENDENCY_VERSIONS:
        raise DiagnosticError(
            f"tokenizer dependency drift: expected={DEPENDENCY_VERSIONS}, actual={versions}"
        )
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.dont_write_bytecode = True
    attempt_string = str(ATTEMPT_2)
    if attempt_string not in sys.path:
        sys.path.insert(0, attempt_string)
    from assets.tokenization_kimi import TikTokenTokenizer

    tokenizer = TikTokenTokenizer.from_pretrained(ASSETS, local_files_only=True)
    class_name = f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}"
    if class_name != "assets.tokenization_kimi.TikTokenTokenizer":
        raise DiagnosticError(f"unexpected tokenizer class: {class_name}")
    marker_ids = {
        name: tokenizer.encode(text, add_special_tokens=False)
        for name, text in MARKERS.items()
    }
    if marker_ids != {
        "think_start": [163606],
        "think_end": [163607],
        "tool_start": [163595],
    }:
        raise DiagnosticError(f"marker IDs changed: {marker_ids}")
    return tokenizer, {
        "class": class_name,
        "dependency_versions": versions,
        "marker_ids": marker_ids,
        "asset_manifest_sha256": ATTEMPT_2_BINDINGS["ASSET_SHA256SUMS"],
    }


def read_frozen_prompts() -> dict[str, dict[str, Any]]:
    verify_file(FROZEN, FROZEN_SHA256, "frozen panel source")
    with FROZEN.open("rb") as source:
        with zstandard.ZstdDecompressor().stream_reader(source) as reader:
            raw_lines = reader.read().splitlines()
    if len(raw_lines) != 800:
        raise DiagnosticError(f"expected 800 frozen rows, got {len(raw_lines)}")
    rows = [json.loads(line) for line in raw_lines]
    tiers = {
        n: [row for row in rows if len(row.get("constraints", [])) == n]
        for n in (1, 2, 4, 8)
    }
    if {n: len(value) for n, value in tiers.items()} != {1: 200, 2: 200, 4: 200, 8: 200}:
        raise DiagnosticError("frozen tier cardinality changed")
    result = {}
    for case in PANEL:
        physical = rows[case.physical_line - 1]
        indexed = tiers[case.n][case.index]
        if physical != indexed:
            raise DiagnosticError(f"{case.key}: physical/tier index mapping changed")
        prompt = physical.get("prompt")
        if not isinstance(prompt, str) or sha_bytes(prompt.encode()) != case.prompt_sha256:
            raise DiagnosticError(f"{case.key}: frozen prompt changed")
        result[case.key] = physical
    return result


def sealed_panel() -> dict[str, dict[str, Any]]:
    payload = read_json(ATTEMPT_2 / "LOCAL_TOKENIZATION.json")
    if (
        payload.get("status") != "complete-offline-before-network"
        or payload.get("network_calls") != 0
        or payload.get("live_tokenize_endpoint_calls") != 0
        or payload.get("panel_tokenization_records_sha256")
        != PANEL_TOKENIZATION_SHA256
    ):
        raise DiagnosticError("attempt-2 local-tokenization payload semantics changed")
    panel = payload.get("panel")
    if not isinstance(panel, list) or [item.get("key") for item in panel] != [
        case.key for case in PANEL
    ]:
        raise DiagnosticError("attempt-2 sealed panel order/cardinality changed")
    result = {}
    for case, item in zip(PANEL, panel, strict=True):
        ids = item.get("prompt_token_ids")
        if (
            item.get("prompt_sha256") != case.prompt_sha256
            or not isinstance(ids, list)
            or not ids
            or not all(exact_int(value) for value in ids)
            or item.get("prompt_token_count") != len(ids)
            or item.get("prompt_token_ids_sha256")
            != sha_bytes(canonical_json_bytes(ids))
            or item.get("wrapper_equals_direct_tiktoken") is not True
            or item.get("local_decode_equals_rendered") is not True
        ):
            raise DiagnosticError(f"{case.key}: invalid sealed prompt tokenization")
        result[case.key] = item
    return result


def request_contract() -> dict[str, Any]:
    return {
        "schema": "bf16-parser-attempt3-request-contract-v1",
        "panel_order": [case.key for case in PANEL],
        "request_count": EXPECTED_CALLS,
        "serial_concurrency": 1,
        "one_request_per_prompt": True,
        "http": {
            "method": "POST",
            "path": "/v1/chat/completions",
            "stream": False,
            "no_other_network_requests": True,
            "no_retries": True,
        },
        "fixed_fields": {
            "model": MODEL,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "max_tokens": MAX_TOKENS,
            "seed": SEED,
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
        },
        "per_case_fields": ["messages[0].content", "input_ids"],
        "seed_note": "seed 42 is retained for request parity; determinism is not assumed",
        "same_response_evidence": {
            "parsed_channels": "choices[0].message.content/reasoning_content",
            "exact_output_ids": "choices[0].meta_info.output_token_logprobs[*][1]",
            "prompt_echo": "choices[0].prompt_token_ids",
            "never_join_token_text": True,
            "joint_decode": True,
        },
        "count_invariant": (
            "len(exact IDs) == meta.output_token_logprobs_length == "
            "meta.completion_tokens == usage.completion_tokens == "
            "len(choice.logprobs.content)"
        ),
        "stop_trim": {
            "integer": "must equal final output ID; remove exactly that final ID before joint decode",
            "string": "jointly decode all exact IDs; trim at first exact occurrence",
            "null": "jointly decode all exact IDs without trimming",
        },
        "kimi_split": {
            "force_reasoning": True,
            "strip_all_repeated_leading_think_start": True,
            "think_end_precedes_tool_marker_regardless_of_position": True,
            "think_end": "split first occurrence and remove marker",
            "tool_fallback": "split first occurrence and preserve marker in content",
            "no_transition": "all text is reasoning and content is empty",
        },
        "sglang_commit": SGLANG_COMMIT,
        "source_sha256": SOURCE_SHA256,
        "tokenizer_asset_manifest_sha256": ATTEMPT_2_BINDINGS["ASSET_SHA256SUMS"],
        "local_tokenization_payload_sha256": ATTEMPT_2_BINDINGS["LOCAL_TOKENIZATION.json"],
    }


def chat_payload(prompt: str, prompt_ids: list[int]) -> dict[str, Any]:
    payload = dict(request_contract()["fixed_fields"])
    payload["messages"] = [{"role": "user", "content": prompt}]
    payload["input_ids"] = prompt_ids
    return payload


def independent_kimi_split(text: str) -> dict[str, Any]:
    stripped_count = 0
    while text.startswith(MARKERS["think_start"]):
        text = text[len(MARKERS["think_start"]) :]
        stripped_count += 1
    think_position = text.find(MARKERS["think_end"])
    if think_position >= 0:
        suffix = think_position + len(MARKERS["think_end"])
        return {
            "reasoning_content": text[:think_position],
            "content": text[suffix:],
            "transition": "think_end",
            "transition_position": think_position,
            "stripped_leading_think_count": stripped_count,
        }
    tool_position = text.find(MARKERS["tool_start"])
    if tool_position >= 0:
        return {
            "reasoning_content": text[:tool_position],
            "content": text[tool_position:],
            "transition": "tool_start",
            "transition_position": tool_position,
            "stripped_leading_think_count": stripped_count,
        }
    return {
        "reasoning_content": text,
        "content": "",
        "transition": None,
        "transition_position": None,
        "stripped_leading_think_count": stripped_count,
    }


def normalize_channel(value: Any, label: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise DiagnosticError(f"{label} must be string or null")
    return value


def trim_stop(tokenizer: Any, ids: list[int], matched: Any) -> dict[str, Any]:
    if matched is None:
        decoded = tokenizer.decode(ids, skip_special_tokens=False)
        return {
            "matched_stop": None,
            "rule": "null_decode_all",
            "decoded_all": decoded,
            "effective_text": decoded,
            "effective_ids": ids,
        }
    if exact_int(matched):
        if not ids or ids[-1] != matched:
            raise DiagnosticError("integer matched stop is not the final exact output ID")
        effective_ids = ids[:-1]
        return {
            "matched_stop": matched,
            "rule": "integer_remove_exactly_final_id",
            "decoded_all": tokenizer.decode(ids, skip_special_tokens=False),
            "effective_text": tokenizer.decode(effective_ids, skip_special_tokens=False),
            "effective_ids": effective_ids,
        }
    if isinstance(matched, str):
        if not matched:
            raise DiagnosticError("matched string stop must be nonempty")
        decoded = tokenizer.decode(ids, skip_special_tokens=False)
        position = decoded.find(matched)
        if position < 0:
            raise DiagnosticError("matched string stop is absent from jointly decoded IDs")
        return {
            "matched_stop": matched,
            "rule": "string_trim_first_occurrence_after_joint_decode",
            "decoded_all": decoded,
            "effective_text": decoded[:position],
            "effective_ids": ids,
            "string_stop_position": position,
        }
    raise DiagnosticError("matched stop must be an exact integer, string, or null")


def classify(
    *, finish_reason: str, independent: dict[str, Any], parsed: dict[str, str]
) -> dict[str, Any]:
    matches = (
        independent["content"] == parsed["content"]
        and independent["reasoning_content"] == parsed["reasoning_content"]
    )
    if finish_reason != "stop":
        classification = "inconclusive_finish_reason"
    elif not matches:
        classification = "parser_fault"
    elif independent["transition"] is None:
        classification = "model_omitted_transition"
    elif not independent["content"]:
        classification = "model_omitted_answer_suffix"
    else:
        classification = "healthy"
    return {
        "classification": classification,
        "parsed_matches_independent_split": matches,
        "independent_split": independent,
        "parsed_channels": parsed,
        "finish_reason": finish_reason,
        "evidence_clean": True,
        "escalation_recommendation": (
            "do not attribute causality from this non-stop generation"
            if classification == "inconclusive_finish_reason"
            else None
        ),
    }


def extract_and_analyze(
    response: dict[str, Any], expected_prompt_ids: list[int], tokenizer: Any
) -> dict[str, Any]:
    if response.get("model") != MODEL:
        raise DiagnosticError(f"unexpected response model: {response.get('model')!r}")
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise DiagnosticError("response must contain exactly one choice")
    choice = choices[0]
    if not isinstance(choice, dict) or choice.get("index") != 0:
        raise DiagnosticError("choice identity mismatch")
    prompt_ids = choice.get("prompt_token_ids")
    if (
        not isinstance(prompt_ids, list)
        or not all(exact_int(value) for value in prompt_ids)
        or prompt_ids != expected_prompt_ids
    ):
        raise DiagnosticError("response prompt_token_ids do not exactly echo input_ids")
    meta = choice.get("meta_info")
    if not isinstance(meta, dict):
        raise DiagnosticError("choice.meta_info is missing")
    triples = meta.get("output_token_logprobs")
    if not isinstance(triples, list):
        raise DiagnosticError("meta_info.output_token_logprobs is missing")
    ids = []
    for index, entry in enumerate(triples):
        if not isinstance(entry, list) or len(entry) < 2 or not exact_int(entry[1]):
            raise DiagnosticError(f"output_token_logprobs[{index}][1] is not an exact integer")
        ids.append(entry[1])
    openai_logprobs = (choice.get("logprobs") or {}).get("content")
    if not isinstance(openai_logprobs, list):
        raise DiagnosticError("choice.logprobs.content is missing")
    usage = response.get("usage")
    if not isinstance(usage, dict):
        raise DiagnosticError("response usage is missing")
    counts = {
        "exact_output_ids": len(ids),
        "meta_output_token_logprobs_length": meta.get("output_token_logprobs_length"),
        "meta_completion_tokens": meta.get("completion_tokens"),
        "usage_completion_tokens": usage.get("completion_tokens"),
        "openai_logprobs_content": len(openai_logprobs),
    }
    if not all(exact_int(value) for value in counts.values()) or len(set(counts.values())) != 1:
        raise DiagnosticError(f"completion-token count invariant failed: {counts}")
    meta_finish = meta.get("finish_reason")
    if not isinstance(meta_finish, dict) or not isinstance(meta_finish.get("type"), str):
        raise DiagnosticError("meta finish_reason schema mismatch")
    finish_reason = choice.get("finish_reason")
    if finish_reason != meta_finish["type"]:
        raise DiagnosticError("choice/meta finish_reason mismatch")
    choice_matched_present = "matched_stop" in choice
    choice_matched = choice.get("matched_stop")
    meta_matched = meta_finish.get("matched")
    if choice_matched_present and choice_matched != meta_matched:
        raise DiagnosticError("choice/meta matched stop mismatch")
    stop = trim_stop(tokenizer, ids, meta_matched)
    message = choice.get("message")
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise DiagnosticError("assistant message schema mismatch")
    parsed = {
        "content": normalize_channel(message.get("content"), "message.content"),
        "reasoning_content": normalize_channel(
            message.get("reasoning_content"), "message.reasoning_content"
        ),
    }
    independent = independent_kimi_split(stop["effective_text"])
    analysis = classify(
        finish_reason=finish_reason, independent=independent, parsed=parsed
    )
    return {
        "exact_output_token_ids": ids,
        "exact_output_token_ids_sha256": sha_bytes(canonical_json_bytes(ids)),
        "prompt_token_ids_match": True,
        "count_invariant": counts,
        "stop_trim": stop,
        "analysis": analysis,
        "response_id": response.get("id"),
        "usage": usage,
        "meta_info": meta,
    }


def fixture_response(
    tokenizer: Any,
    raw_text: str,
    *,
    content: str | None,
    reasoning: str | None,
    finish_reason: str = "stop",
    matched: Any = None,
    terminal_id: int | None = None,
) -> tuple[dict[str, Any], list[int]]:
    ids = tokenizer.encode(raw_text, add_special_tokens=False)
    if terminal_id is not None:
        ids.append(terminal_id)
    prompt_ids = [1, 2, 3]
    triples = [[-0.1, token_id, "ignored-token-text"] for token_id in ids]
    return (
        {
            "id": "fixture",
            "model": MODEL,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": content,
                        "reasoning_content": reasoning,
                    },
                    "finish_reason": finish_reason,
                    "matched_stop": matched,
                    "prompt_token_ids": prompt_ids,
                    "meta_info": {
                        "finish_reason": {"type": finish_reason, "matched": matched},
                        "completion_tokens": len(ids),
                        "output_token_logprobs_length": len(ids),
                        "output_token_logprobs": triples,
                    },
                    "logprobs": {"content": [{} for _ in ids]},
                }
            ],
            "usage": {"completion_tokens": len(ids), "prompt_tokens": len(prompt_ids)},
        },
        prompt_ids,
    )


def run_self_tests(tokenizer: Any) -> dict[str, Any]:
    fixtures = []

    def check(name: str, expected: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        response, prompt_ids = fixture_response(tokenizer, *args, **kwargs)
        result = extract_and_analyze(response, prompt_ids, tokenizer)
        actual = result["analysis"]["classification"]
        if actual != expected:
            raise DiagnosticError(f"fixture {name}: expected {expected}, got {actual}")
        fixtures.append({"name": name, "classification": actual})
        return result

    check(
        "healthy",
        "healthy",
        "reason</think>answer",
        content=" answer",
        reasoning="reason ",
    )
    repeated = independent_kimi_split("<think><think>reason</think>answer")
    if (
        repeated["stripped_leading_think_count"] != 2
        or repeated["reasoning_content"] != "reason"
        or repeated["content"] != "answer"
    ):
        raise DiagnosticError("repeated leading think markers were not all stripped")
    fixtures.append(
        {
            "name": "repeated-leading-think",
            "stripped_count": repeated["stripped_leading_think_count"],
        }
    )
    precedence = independent_kimi_split(
        "<think>r<|tool_calls_section_begin|>x</think>a"
    )
    if (
        precedence["transition"] != "think_end"
        or precedence["reasoning_content"]
        != "r<|tool_calls_section_begin|>x"
        or precedence["content"] != "a"
    ):
        raise DiagnosticError("think_end did not take precedence over tool marker")
    fixtures.append({"name": "think-end-precedence", "transition": "think_end"})
    check(
        "omitted-transition",
        "model_omitted_transition",
        "reason only",
        content=None,
        reasoning="reason only",
    )
    check(
        "omitted-answer-suffix",
        "model_omitted_answer_suffix",
        "reason</think>",
        content=None,
        reasoning="reason ",
    )
    check(
        "parser-fault",
        "parser_fault",
        "reason</think>answer",
        content=None,
        reasoning="reason ",
    )
    check(
        "non-stop-inconclusive",
        "inconclusive_finish_reason",
        "reason</think>answer",
        content=" answer",
        reasoning="reason ",
        finish_reason="length",
    )
    utf8 = check(
        "utf8-split-token",
        "model_omitted_transition",
        "🙂",
        content=None,
        reasoning="🙂",
    )
    utf8_ids = utf8["exact_output_token_ids"]
    if utf8_ids != [5885, 46813] or utf8["stop_trim"]["effective_text"] != "🙂":
        raise DiagnosticError("UTF-8 split-token golden changed")
    per_token_text = "".join(tokenizer.decode([token_id]) for token_id in utf8_ids)
    if per_token_text == "🙂":
        raise DiagnosticError("UTF-8 fixture no longer demonstrates joint-decode necessity")
    fixtures[-1].update(
        {
            "ids": utf8_ids,
            "joint_decode": "🙂",
            "per_token_decode_join_differs": True,
        }
    )
    terminal_id = tokenizer.eos_token_id
    if not exact_int(terminal_id):
        raise DiagnosticError("tokenizer EOS ID is not an exact integer")
    terminal = check(
        "terminal-integer-stop",
        "healthy",
        "reason</think>answer",
        content=" answer",
        reasoning="reason ",
        matched=terminal_id,
        terminal_id=terminal_id,
    )
    if terminal["stop_trim"]["effective_ids"][-1:] == [terminal_id]:
        raise DiagnosticError("terminal integer stop was not removed")
    string_stop = check(
        "string-stop",
        "healthy",
        "reason</think>answer STOP ignored",
        content=" answer",
        reasoning="reason ",
        matched=" STOP",
    )
    if string_stop["stop_trim"]["rule"] != "string_trim_first_occurrence_after_joint_decode":
        raise DiagnosticError("string stop did not use the frozen trim rule")
    bad_count, prompt_ids = fixture_response(
        tokenizer, "reason</think>answer", content=" answer", reasoning="reason "
    )
    bad_count["usage"]["completion_tokens"] += 1
    try:
        extract_and_analyze(bad_count, prompt_ids, tokenizer)
    except DiagnosticError:
        pass
    else:
        raise DiagnosticError("count-invariant tamper fixture was accepted")
    fixtures.append({"name": "count-tamper", "rejected": True})
    bad_prompt, prompt_ids = fixture_response(
        tokenizer, "reason</think>answer", content=" answer", reasoning="reason "
    )
    bad_prompt["choices"][0]["prompt_token_ids"] = [*prompt_ids, 4]
    try:
        extract_and_analyze(bad_prompt, prompt_ids, tokenizer)
    except DiagnosticError:
        pass
    else:
        raise DiagnosticError("prompt-echo tamper fixture was accepted")
    fixtures.append({"name": "prompt-echo-tamper", "rejected": True})
    manifest_entries = {"a": "0" * 64, "b": "1" * 64}
    valid_manifest = (
        f"{'0' * 64}  a\n{'1' * 64}  b\n"
    ).encode()
    verify_manifest_bytes(valid_manifest, manifest_entries, "self-test")
    try:
        verify_manifest_bytes(valid_manifest + b"tamper", manifest_entries, "self-test")
    except DiagnosticError:
        pass
    else:
        raise DiagnosticError("offline-manifest tamper fixture was accepted")
    fixtures.append({"name": "offline-manifest-tamper", "rejected": True})
    return {
        "status": "pass",
        "fixture_count": len(fixtures),
        "fixtures": fixtures,
        "live_calls": 0,
        "tokenize_endpoint_calls": 0,
        "detokenize_endpoint_calls": 0,
        "per_token_text_join_used_for_evidence": False,
    }


def offline_preflight() -> dict[str, Any]:
    bindings = verify_bindings()
    tokenizer, tokenizer_info = load_tokenizer()
    frozen = read_frozen_prompts()
    panel = sealed_panel()
    for case in PANEL:
        rendered = (
            "<|im_user|>user<|im_middle|>"
            + frozen[case.key]["prompt"]
            + "<|im_end|><|im_assistant|>assistant<|im_middle|><think>"
        )
        if tokenizer.encode(rendered) != panel[case.key]["prompt_token_ids"]:
            raise DiagnosticError(f"{case.key}: sealed prompt IDs no longer encode from prompt")
    tests = run_self_tests(tokenizer)
    contract = request_contract()
    return {
        "schema": SCHEMA,
        "status": "pass-offline",
        "runner_sha256": sha_file(Path(__file__).resolve()),
        "request_contract": contract,
        "request_contract_sha256": sha_bytes(canonical_json_bytes(contract)),
        "bindings": bindings,
        "tokenizer": tokenizer_info,
        "frozen_sha256": FROZEN_SHA256,
        "panel": [
            {
                "key": case.key,
                "role": case.role,
                "prompt_sha256": case.prompt_sha256,
                "prompt_token_count": panel[case.key]["prompt_token_count"],
                "prompt_token_ids_sha256": panel[case.key]["prompt_token_ids_sha256"],
            }
            for case in PANEL
        ],
        "self_tests": tests,
        "network_calls": 0,
    }


def seal_offline() -> dict[str, Any]:
    paths = [
        ROOT / "REQUEST_CONTRACT.json",
        ROOT / "OFFLINE_PREFLIGHT.json",
        ROOT / "OFFLINE_SHA256SUMS",
        ROOT / "_OFFLINE_COMPLETE.json",
    ]
    existing = [path.name for path in paths if path.exists()]
    if existing:
        raise DiagnosticError(f"refusing to overwrite offline evidence: {existing}")
    preflight = offline_preflight()
    atomic_json(ROOT / "REQUEST_CONTRACT.json", preflight["request_contract"])
    atomic_json(ROOT / "OFFLINE_PREFLIGHT.json", preflight)
    entries = {
        "run_bf16_parser_diag_same_sequence.py": preflight["runner_sha256"],
        "REQUEST_CONTRACT.json": sha_file(ROOT / "REQUEST_CONTRACT.json"),
        "OFFLINE_PREFLIGHT.json": sha_file(ROOT / "OFFLINE_PREFLIGHT.json"),
    }
    manifest = "".join(f"{digest}  {name}\n" for name, digest in entries.items()).encode()
    atomic_write(ROOT / "OFFLINE_SHA256SUMS", manifest)
    seal = {
        "schema": "bf16-parser-attempt3-offline-seal-v1",
        "status": "complete-offline-no-network",
        "runner_sha256": preflight["runner_sha256"],
        "request_contract_sha256": preflight["request_contract_sha256"],
        "offline_preflight_sha256": entries["OFFLINE_PREFLIGHT.json"],
        "manifest_sha256": sha_file(ROOT / "OFFLINE_SHA256SUMS"),
        "manifested_file_count": len(entries),
        "network_calls": 0,
        "expected_live_chat_calls": EXPECTED_CALLS,
    }
    atomic_json(ROOT / "_OFFLINE_COMPLETE.json", seal)
    return verify_offline_seal()


def verify_offline_seal() -> dict[str, Any]:
    paths = {
        "contract": ROOT / "REQUEST_CONTRACT.json",
        "preflight": ROOT / "OFFLINE_PREFLIGHT.json",
        "manifest": ROOT / "OFFLINE_SHA256SUMS",
        "seal": ROOT / "_OFFLINE_COMPLETE.json",
    }
    if any(not path.is_file() or path.is_symlink() for path in paths.values()):
        raise DiagnosticError("offline evidence is missing or unsafe")
    runner_sha = sha_file(Path(__file__).resolve())
    contract_sha = sha_file(paths["contract"])
    preflight_sha = sha_file(paths["preflight"])
    entries = {
        "run_bf16_parser_diag_same_sequence.py": runner_sha,
        "REQUEST_CONTRACT.json": contract_sha,
        "OFFLINE_PREFLIGHT.json": preflight_sha,
    }
    verify_manifest_bytes(paths["manifest"].read_bytes(), entries, "offline")
    if read_json(paths["contract"]) != request_contract():
        raise DiagnosticError("sealed request contract differs from runner contract")
    preflight = read_json(paths["preflight"])
    seal = read_json(paths["seal"])
    if (
        preflight.get("runner_sha256") != runner_sha
        or preflight.get("request_contract_sha256") != contract_sha
        or preflight.get("network_calls") != 0
        or seal.get("status") != "complete-offline-no-network"
        or seal.get("runner_sha256") != runner_sha
        or seal.get("request_contract_sha256") != contract_sha
        or seal.get("offline_preflight_sha256") != preflight_sha
        or seal.get("manifest_sha256") != sha_file(paths["manifest"])
        or seal.get("manifested_file_count") != 3
        or seal.get("network_calls") != 0
        or seal.get("expected_live_chat_calls") != EXPECTED_CALLS
    ):
        raise DiagnosticError("offline completion seal semantics mismatch")
    return {
        "status": "verified",
        "runner_sha256": runner_sha,
        "request_contract_sha256": contract_sha,
        "offline_preflight_sha256": preflight_sha,
        "offline_manifest_sha256": sha_file(paths["manifest"]),
        "offline_seal_sha256": sha_file(paths["seal"]),
    }


class EndpointClient:
    def __init__(self, endpoint: str, timeout: float):
        parsed = urllib.parse.urlsplit(endpoint)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise DiagnosticError("--endpoint must be an HTTP(S) origin")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise DiagnosticError("endpoint credentials/query/fragment are forbidden")
        if parsed.path not in {"", "/"}:
            raise DiagnosticError("--endpoint must not contain an API path")
        self.scheme = parsed.scheme
        self.host = parsed.hostname or ""
        self.port = parsed.port
        self.origin = f"{parsed.scheme}://{parsed.netloc}".rstrip("/")
        self.timeout = timeout
        self.calls_started = 0

    def _connection(self) -> http.client.HTTPConnection:
        if self.scheme == "https":
            return http.client.HTTPSConnection(
                self.host,
                self.port,
                timeout=self.timeout,
                context=ssl.create_default_context(),
            )
        return http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)

    def chat(self, payload: dict[str, Any], raw_path: Path) -> dict[str, Any]:
        if self.calls_started >= EXPECTED_CALLS:
            raise DiagnosticError("refusing chat call beyond frozen eight-call budget")
        body = canonical_json_bytes(payload)
        connection = self._connection()
        self.calls_started += 1
        try:
            connection.request(
                "POST",
                "/v1/chat/completions",
                body=body,
                headers={"Accept": "application/json", "Content-Type": "application/json"},
            )
            response = connection.getresponse()
            raw = response.read()
            atomic_write(raw_path, raw)
            result = {
                "status": response.status,
                "headers": {
                    key.lower(): value
                    for key, value in response.getheaders()
                    if key.lower()
                    in {"content-type", "date", "server", "x-request-id", "x-modal-request-id"}
                },
                "raw_path": raw_path.name,
                "raw_sha256": sha_bytes(raw),
                "raw_length": len(raw),
            }
            try:
                result["json"] = json.loads(raw)
            except Exception as error:
                result["json_error"] = f"{type(error).__name__}: {error}"
            return result
        finally:
            connection.close()


@contextlib.contextmanager
def live_lock() -> Iterable[None]:
    lock_path = ROOT / "runner.lock"
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise DiagnosticError("another attempt-3 live runner holds runner.lock") from error
        os.ftruncate(descriptor, 0)
        os.write(descriptor, canonical_json_bytes({"pid": os.getpid(), "at": utc_now()}))
        os.fsync(descriptor)
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def seal_live(run_dir: Path, result: dict[str, Any]) -> dict[str, Any]:
    atomic_json(run_dir / "RESULT.json", result)
    files = sorted(
        path
        for path in run_dir.rglob("*")
        if path.is_file() and path.name not in {"SHA256SUMS", "_COMPLETE.json"}
    )
    entries = {
        path.relative_to(run_dir).as_posix(): sha_file(path)
        for path in files
    }
    atomic_write(
        run_dir / "SHA256SUMS",
        "".join(f"{digest}  {name}\n" for name, digest in entries.items()).encode(),
    )
    seal = {
        "schema": "bf16-parser-attempt3-live-seal-v1",
        "status": "complete",
        "runner_sha256": result["runner_sha256"],
        "request_contract_sha256": result["request_contract_sha256"],
        "chat_calls_started": result["chat_calls_started"],
        "chat_calls_completed": result["chat_calls_completed"],
        "one_request_per_panel_case": True,
        "manifest_sha256": sha_file(run_dir / "SHA256SUMS"),
        "manifested_file_count": len(entries),
    }
    atomic_json(run_dir / "_COMPLETE.json", seal)
    return seal


def run_live(endpoint: str, timeout: float, expected_runner_sha256: str) -> dict[str, Any]:
    actual_runner_sha = sha_file(Path(__file__).resolve())
    if expected_runner_sha256 != actual_runner_sha:
        raise DiagnosticError(
            f"reviewed runner SHA mismatch: expected {expected_runner_sha256}, actual {actual_runner_sha}"
        )
    offline = verify_offline_seal()
    bindings = verify_bindings()
    tokenizer, _ = load_tokenizer()
    rows = read_frozen_prompts()
    tokenized = sealed_panel()
    run_dir = ROOT / "live-run"
    if run_dir.exists():
        raise DiagnosticError("refusing to overwrite attempt-3/live-run")
    ensure_dir(run_dir)
    client = EndpointClient(endpoint, timeout)
    completed = 0
    results = []
    try:
        for ordinal, case in enumerate(PANEL, 1):
            case_dir = run_dir / f"{ordinal:02d}-{case.key}"
            ensure_dir(case_dir)
            prompt = rows[case.key]["prompt"]
            prompt_ids = tokenized[case.key]["prompt_token_ids"]
            payload = chat_payload(prompt, prompt_ids)
            request_record = {
                "schema": SCHEMA,
                "ordinal": ordinal,
                "case": dataclasses.asdict(case),
                "status": "started",
                "started_at_utc": utc_now(),
                "request_sha256": sha_bytes(canonical_json_bytes(payload)),
                "request": payload,
                "calls_started_before": client.calls_started,
            }
            record_path = case_dir / "CASE.json"
            atomic_json(record_path, request_record)
            transport = client.chat(payload, case_dir / "response.body")
            if transport["status"] != 200 or not isinstance(transport.get("json"), dict):
                raise DiagnosticError(
                    f"{case.key}: HTTP/JSON failure status={transport['status']} "
                    f"error={transport.get('json_error')}"
                )
            analysis = extract_and_analyze(transport["json"], prompt_ids, tokenizer)
            request_record.update(
                {
                    "status": "complete",
                    "completed_at_utc": utc_now(),
                    "calls_started_after": client.calls_started,
                    "transport": transport,
                    "analysis": analysis,
                }
            )
            atomic_json(record_path, request_record)
            completed += 1
            results.append(
                {
                    "ordinal": ordinal,
                    "key": case.key,
                    "role": case.role,
                    "classification": analysis["analysis"]["classification"],
                    "response_sha256": transport["raw_sha256"],
                    "output_token_ids_sha256": analysis["exact_output_token_ids_sha256"],
                    "output_token_count": len(analysis["exact_output_token_ids"]),
                }
            )
        if client.calls_started != EXPECTED_CALLS or completed != EXPECTED_CALLS:
            raise DiagnosticError(
                f"call-count invariant failed: started={client.calls_started}, completed={completed}"
            )
        result = {
            "schema": SCHEMA,
            "status": "complete",
            "completed_at_utc": utc_now(),
            "runner_sha256": actual_runner_sha,
            "request_contract_sha256": offline["request_contract_sha256"],
            "endpoint_origin": client.origin,
            "chat_calls_started": client.calls_started,
            "chat_calls_completed": completed,
            "serial_concurrency": 1,
            "retries": 0,
            "other_network_calls": 0,
            "tokenize_endpoint_calls": 0,
            "detokenize_endpoint_calls": 0,
            "stage_2_calls": 0,
            "per_token_text_join_used_for_evidence": False,
            "bindings": bindings,
            "cases": results,
        }
        seal = seal_live(run_dir, result)
        return {"result": result, "seal": seal}
    except Exception as error:
        atomic_json(
            run_dir / "_FAILED.json",
            {
                "schema": SCHEMA,
                "status": "failed",
                "failed_at_utc": utc_now(),
                "runner_sha256": actual_runner_sha,
                "request_contract_sha256": offline["request_contract_sha256"],
                "chat_calls_started": client.calls_started,
                "chat_calls_completed": completed,
                "retries": 0,
                "other_network_calls": 0,
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            },
        )
        raise


@contextlib.contextmanager
def sockets_forbidden() -> Iterable[None]:
    original_socket = socket.socket

    def denied(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("offline mode attempted to open a socket")

    socket.socket = denied  # type: ignore[assignment]
    try:
        yield
    finally:
        socket.socket = original_socket  # type: ignore[assignment]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--self-test", action="store_true")
    modes.add_argument("--seal-offline", action="store_true")
    modes.add_argument("--run", action="store_true")
    parser.add_argument("--endpoint")
    parser.add_argument("--timeout", type=float, default=7200.0)
    parser.add_argument("--expected-runner-sha256")
    args = parser.parse_args()
    try:
        if not args.run:
            if args.endpoint or args.expected_runner_sha256:
                raise DiagnosticError("offline modes reject endpoint/live SHA arguments")
            with sockets_forbidden():
                if args.preflight:
                    result = offline_preflight()
                elif args.self_test:
                    verify_bindings()
                    tokenizer, _ = load_tokenizer()
                    result = run_self_tests(tokenizer)
                else:
                    result = seal_offline()
        else:
            if not args.endpoint or not args.expected_runner_sha256:
                raise DiagnosticError(
                    "--run requires --endpoint and --expected-runner-sha256"
                )
            if args.timeout <= 0:
                raise DiagnosticError("--timeout must be positive")
            with live_lock():
                result = run_live(
                    args.endpoint, args.timeout, args.expected_runner_sha256
                )
        print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
        return 0
    except Exception as error:
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
