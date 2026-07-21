#!/usr/bin/env python3
"""Fail-closed 50-call gate for the BF16/BF16-KV/FlashInfer reference.

Offline modes never open a socket.  A successful live run makes exactly fifty
serial, non-streaming chat-completion calls with no retries and no readiness,
tokenize, detokenize, model-list, or judge calls.  Each raw response is retained;
the parsed channels and exact output token IDs are taken from that same response.

This is an endpoint/evidence gate, not a benchmark score.  It exports an exact
judge-input bundle but deliberately performs no judging.  The official judge is
run only after this gate says it is safe to spend the full 800-call budget.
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


SCHEMA = "bf16-bf16kv-flashinfer-reference-gate-v1"
ROOT = Path(__file__).resolve().parent
FROZEN = Path(
    "/home/ec2-user/code/namazu_quality/jfbench/data/"
    "jfbench_frozen_v3_seed42/test.jsonl.zst"
)
FROZEN_SHA256 = "fa28dca73559e5920774c51b448cb2313456e35890a43e4b243c869ce877967b"
ATTEMPT_2 = Path(
    "/home/ec2-user/code/namazu_quality/jfbench/data/recovery/"
    "bf16-parser-diag-fp8kv-tokenspeed-20260718T0540Z/"
    "attempt-2-local-tokenizer"
)
ASSETS = ATTEMPT_2 / "assets"
SOURCE_ROOT = Path("/home/ec2-user/code/sakana/.worktrees/sglang-namazu-v3/python/sglang")
SGLANG_COMMIT = "d01bd99bf2d8aadb1b7f8c76ed6ca534337cb6c3"

EXPECTED_CALLS = 50
MAX_TOKENS = 32_000
TEMPERATURE = 0.6
TOP_P = 0.95
REQUEST_SEED = 42
SELECTION_SALT = "bf16-bf16kv-flashinfer-reference-gate-20260719-v1"
TIERS = (1, 2, 4, 8)
MARKERS = {
    "think_start": "<think>",
    "think_end": "</think>",
    "tool_start": "<|tool_calls_section_begin|>",
}

ASSET_SHA256 = {
    "chat_template.jinja": "c0e89eeb4886b9538b4f96d3e27e773c80d723bf4e4a6378d402cc6c905fa402",
    "tiktoken.model": "b6c497a7469b33ced9c38afb1ad6e47f03f5e5dc05f15930799210ec050c5103",
    "tokenization_kimi.py": "2ab1ffb6f5c4380758bd8d9752ff1041c09024182676a4311528fbdf92fb9599",
    "tokenizer_config.json": "3568e0050b222606e3986bee096f73b8513f5d33632d686c20b88bf1c64219d8",
    "tool_declaration_ts.py": "97e09ed262f1cd38f87584eaa46c5d4d5b3c9725dd299b21642f389040794ebc",
}
ASSET_MANIFEST_SHA256 = "d3044a0e10b0794ad0a500c5c100232ff95a6d53441819963e7d38a344c2a1e9"
DEPENDENCY_VERSIONS = {
    "jinja2": "3.1.6",
    "tiktoken": "0.12.0",
    "tokenizers": "0.22.1",
    "transformers": "4.57.1",
}
SOURCE_SHA256 = {
    "srt/entrypoints/openai/protocol.py": "4f4e9714c27509b845f0389528c431ff296de9cfec796fcf91b6e4e77f00a7bc",
    "srt/entrypoints/openai/serving_chat.py": "3217a5a23dd0388c9506b80f343c584a9261210c0e0571f7071d6f7e3ee58278",
    "srt/parser/reasoning_parser.py": "6e2518a9952af1cf96469d213b800f37363e5c7522e05dcfee625f4f1abad76f",
}


@dataclasses.dataclass(frozen=True)
class Case:
    key: str
    n: int
    index: int
    physical_line: int
    role: str
    duplicate_of: str | None = None


HISTORICAL = (
    Case("n2-index041", 2, 41, 242, "historical_anomaly"),
    Case("n2-index065", 2, 65, 266, "historical_anomaly"),
    Case("n4-index054", 4, 54, 455, "historical_anomaly"),
    Case("n4-index197", 4, 197, 598, "historical_anomaly"),
    Case("n8-index134", 8, 134, 735, "historical_anomaly"),
    Case("n8-index173", 8, 173, 774, "historical_anomaly"),
    Case("n2-index120", 2, 120, 321, "historical_control"),
    Case("n8-index137", 8, 137, 738, "historical_control"),
)
CANARIES = (
    Case("canary-duplicate-n2-index041", 2, 41, 242, "duplicate_canary", "n2-index041"),
    Case("canary-duplicate-n8-index137", 8, 137, 738, "duplicate_canary", "n8-index137"),
)


class GateError(RuntimeError):
    pass


def canonical_json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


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


def exact_int(value: Any) -> bool:
    return type(value) is int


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


def verify_file(path: Path, expected: str, label: str) -> str:
    if not path.is_file() or path.is_symlink():
        raise GateError(f"{label} is missing or unsafe")
    actual = sha_file(path)
    if actual != expected:
        raise GateError(f"{label} SHA256 mismatch: {actual}")
    return actual


def expected_manifest(entries: dict[str, str]) -> bytes:
    return "".join(f"{digest}  {name}\n" for name, digest in entries.items()).encode()


def verify_bindings() -> dict[str, Any]:
    verify_file(FROZEN, FROZEN_SHA256, "frozen dataset")
    assets = {
        name: verify_file(ASSETS / name, digest, f"tokenizer asset {name}")
        for name, digest in ASSET_SHA256.items()
    }
    actual_files = {
        path.relative_to(ASSETS).as_posix()
        for path in ASSETS.rglob("*")
        if path.is_file() and not path.name.endswith((".pyc", ".pyo"))
    }
    if actual_files != set(ASSET_SHA256):
        raise GateError(f"tokenizer asset file set changed: {sorted(actual_files)}")
    manifest = ATTEMPT_2 / "ASSET_SHA256SUMS"
    verify_file(manifest, ASSET_MANIFEST_SHA256, "tokenizer asset manifest")
    expected = expected_manifest({f"assets/{name}": digest for name, digest in ASSET_SHA256.items()})
    if manifest.read_bytes() != expected:
        raise GateError("tokenizer asset manifest bytes changed")
    sources = {
        name: verify_file(SOURCE_ROOT / name, digest, f"pinned source {name}")
        for name, digest in SOURCE_SHA256.items()
    }
    return {
        "frozen_dataset": {"path": str(FROZEN), "sha256": FROZEN_SHA256},
        "tokenizer_assets": {"root": str(ASSETS), "manifest_sha256": ASSET_MANIFEST_SHA256, "files": assets},
        "sglang": {"commit": SGLANG_COMMIT, "source_root": str(SOURCE_ROOT), "files": sources},
    }


def load_tokenizer() -> tuple[Any, dict[str, Any]]:
    versions = {name: importlib.metadata.version(name) for name in DEPENDENCY_VERSIONS}
    if versions != DEPENDENCY_VERSIONS:
        raise GateError(f"tokenizer dependency drift: {versions}")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.dont_write_bytecode = True
    parent = str(ATTEMPT_2)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    from assets.tokenization_kimi import TikTokenTokenizer

    tokenizer = TikTokenTokenizer.from_pretrained(ASSETS, local_files_only=True)
    name = f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}"
    if name != "assets.tokenization_kimi.TikTokenTokenizer":
        raise GateError(f"unexpected tokenizer class: {name}")
    marker_ids = {key: tokenizer.encode(value, add_special_tokens=False) for key, value in MARKERS.items()}
    if marker_ids != {"think_start": [163606], "think_end": [163607], "tool_start": [163595]}:
        raise GateError(f"marker IDs changed: {marker_ids}")
    return tokenizer, {"class": name, "dependency_versions": versions, "marker_ids": marker_ids}


def read_rows() -> tuple[list[dict[str, Any]], dict[int, list[dict[str, Any]]]]:
    verify_file(FROZEN, FROZEN_SHA256, "frozen dataset")
    with FROZEN.open("rb") as source:
        with zstandard.ZstdDecompressor().stream_reader(source) as reader:
            lines = reader.read().splitlines()
    if len(lines) != 800:
        raise GateError(f"expected 800 frozen rows, got {len(lines)}")
    rows = [json.loads(line) for line in lines]
    tiers = {n: [row for row in rows if len(row.get("constraints", [])) == n] for n in TIERS}
    if {n: len(value) for n, value in tiers.items()} != {1: 200, 2: 200, 4: 200, 8: 200}:
        raise GateError("frozen tier cardinalities changed")
    return rows, tiers


def rank_digest(n: int, index: int) -> str:
    return sha_bytes(f"{SELECTION_SALT}\0{n}\0{index}".encode())


def build_panel(rows: list[dict[str, Any]], tiers: dict[int, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    fixed = [*HISTORICAL, *CANARIES]
    selected: list[Case] = []
    excluded = {n: {case.index for case in fixed if case.n == n} for n in TIERS}
    for n in TIERS:
        ranked = sorted(
            ((rank_digest(n, index), index) for index in range(200) if index not in excluded[n]),
            key=lambda pair: (pair[0], pair[1]),
        )
        for _digest, index in ranked[:10]:
            selected.append(Case(f"sample-n{n}-index{index:03d}", n, index, rows.index(tiers[n][index]) + 1, "stratified_sample"))
    panel = []
    for ordinal, case in enumerate([*fixed, *selected], 1):
        row = tiers[case.n][case.index]
        if rows[case.physical_line - 1] != row:
            raise GateError(f"{case.key}: physical/tier mapping changed")
        prompt = row.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise GateError(f"{case.key}: prompt missing")
        panel.append(
            {
                "ordinal": ordinal,
                **dataclasses.asdict(case),
                "prompt_sha256": sha_bytes(prompt.encode()),
                "row_sha256": sha_bytes(canonical_json_bytes(row)),
                "data_id": row.get("data_id"),
                "selection_rank_sha256": rank_digest(case.n, case.index) if case.role == "stratified_sample" else None,
            }
        )
    if len(panel) != EXPECTED_CALLS or len({item["key"] for item in panel}) != EXPECTED_CALLS:
        raise GateError("panel count/identity invariant failed")
    sample_counts = {n: sum(item["role"] == "stratified_sample" and item["n"] == n for item in panel) for n in TIERS}
    if sample_counts != {1: 10, 2: 10, 4: 10, 8: 10}:
        raise GateError(f"stratified sample counts changed: {sample_counts}")
    return panel


def panel_contract() -> dict[str, Any]:
    rows, tiers = read_rows()
    panel = build_panel(rows, tiers)
    return {
        "schema": "bf16-reference-gate-panel-v1",
        "frozen_dataset_sha256": FROZEN_SHA256,
        "selection": {
            "salt": SELECTION_SALT,
            "algorithm": "for each tier, SHA256(salt + NUL + n + NUL + zero-based-tier-index), ascending digest then index",
            "sample_per_tier": 10,
            "historical_indices_are_excluded_from_stratified_sample": True,
            "sample_overlap_with_historical": False,
        },
        "order": "8 historical, 2 duplicate canaries, then 10 samples each for n=1,2,4,8",
        "request_count": EXPECTED_CALLS,
        "cases": panel,
    }


def request_contract() -> dict[str, Any]:
    return {
        "schema": "bf16-reference-gate-request-v1",
        "request_count": EXPECTED_CALLS,
        "serial_concurrency": 1,
        "one_response_per_call": True,
        "retries": 0,
        "network": {
            "only_request": "POST {endpoint-origin}/v1/chat/completions",
            "readiness_calls": 0,
            "tokenize_calls": 0,
            "detokenize_calls": 0,
            "model_list_calls": 0,
            "judge_calls": 0,
        },
        "model": "required at live runtime by --model or BF16_REFERENCE_MODEL; response.model must equal it exactly",
        "fixed_fields": {
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "max_tokens": MAX_TOKENS,
            "seed": REQUEST_SEED,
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
        "per_case_fields": ["model", "messages[0].content", "input_ids"],
        "seed_note": "seed is retained for official parity; deterministic inference is not assumed",
        "same_response_evidence": {
            "parsed_channels": "choices[0].message.content/reasoning_content",
            "exact_output_ids": "choices[0].meta_info.output_token_logprobs[*][1]",
            "prompt_echo": "choices[0].prompt_token_ids",
            "raw_body_retained": True,
            "joint_token_id_decode": True,
            "per_token_text_concatenation_forbidden": True,
        },
        "parser_comparison": {
            "exact_match": "accepted",
            "boundary_whitespace_only": "accepted and labeled healthy_boundary_whitespace",
            "any_other_mismatch": "conservative parser_inconclusive; never asserted as parser fault",
        },
        "proceed_gate": {
            "evidence": "50/50 HTTP JSON completions, exact model/prompt/count/stop evidence, and zero parser_inconclusive",
            "complete_response": "50/50 finish_reason=stop, reasoning transition present, and nonempty final content",
            "canaries": "each duplicate has the same prompt/input IDs/request body as its source; output equality is not expected",
            "decision": "proceed only if every evidence, completion, and canary condition passes",
        },
        "judging": {
            "performed_by_runner": False,
            "export": "live-run/JUDGE_INPUTS.jsonl contains exact final text plus frozen row metadata",
            "next_phase": "official Modal-hosted gpt-oss judge after this gate passes; do not mix judge traffic into endpoint evidence",
        },
    }


def local_prompt_ids(tokenizer: Any, prompt: str) -> tuple[str, list[int]]:
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False,
        add_generation_prompt=True, tools=None, return_dict=False, thinking=True,
    )
    expected = f"<|im_user|>user<|im_middle|>{prompt}<|im_end|><|im_assistant|>assistant<|im_middle|><think>"
    if rendered != expected:
        raise GateError("local chat-template rendering changed")
    ids = tokenizer.encode(rendered)
    if not ids or not all(exact_int(value) for value in ids) or tokenizer.decode(ids) != rendered:
        raise GateError("local prompt tokenization round-trip failed")
    return rendered, ids


def chat_payload(model: str, prompt: str, prompt_ids: list[int]) -> dict[str, Any]:
    payload = dict(request_contract()["fixed_fields"])
    payload.update({"model": model, "messages": [{"role": "user", "content": prompt}], "input_ids": prompt_ids})
    return payload


def independent_kimi_split(text: str) -> dict[str, Any]:
    stripped = 0
    while text.startswith(MARKERS["think_start"]):
        text = text[len(MARKERS["think_start"]):]
        stripped += 1
    position = text.find(MARKERS["think_end"])
    if position >= 0:
        return {"reasoning_content": text[:position], "content": text[position + len(MARKERS["think_end"]):],
                "transition": "think_end", "transition_position": position, "stripped_leading_think_count": stripped}
    position = text.find(MARKERS["tool_start"])
    if position >= 0:
        return {"reasoning_content": text[:position], "content": text[position:],
                "transition": "tool_start", "transition_position": position, "stripped_leading_think_count": stripped}
    return {"reasoning_content": text, "content": "", "transition": None,
            "transition_position": None, "stripped_leading_think_count": stripped}


def normalize_channel(value: Any, label: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise GateError(f"{label} must be a string or null")
    return value


def boundary_comparison(independent: dict[str, Any], parsed: dict[str, str]) -> dict[str, Any]:
    exact = all(independent[name] == parsed[name] for name in ("reasoning_content", "content"))
    boundary = (
        independent["reasoning_content"].rstrip() == parsed["reasoning_content"].rstrip()
        and independent["content"].lstrip() == parsed["content"].lstrip()
    )
    return {
        "exact": exact,
        "boundary_whitespace_equivalent": boundary,
        "accepted": exact or boundary,
        "reasoning_trailing_whitespace_delta": len(independent["reasoning_content"]) - len(independent["reasoning_content"].rstrip()) - (len(parsed["reasoning_content"]) - len(parsed["reasoning_content"].rstrip())),
        "content_leading_whitespace_delta": len(independent["content"]) - len(independent["content"].lstrip()) - (len(parsed["content"]) - len(parsed["content"].lstrip())),
    }


def trim_stop(tokenizer: Any, ids: list[int], matched: Any) -> dict[str, Any]:
    decoded_all = tokenizer.decode(ids, skip_special_tokens=False)
    if matched is None:
        return {"matched_stop": None, "rule": "decode_all", "decoded_all": decoded_all,
                "effective_text": decoded_all, "effective_ids": ids}
    if exact_int(matched):
        if not ids or ids[-1] != matched:
            raise GateError("integer matched stop is not the final exact output ID")
        effective = ids[:-1]
        return {"matched_stop": matched, "rule": "remove_exactly_final_integer_stop",
                "decoded_all": decoded_all, "effective_text": tokenizer.decode(effective, skip_special_tokens=False),
                "effective_ids": effective}
    if isinstance(matched, str) and matched:
        position = decoded_all.find(matched)
        if position < 0:
            raise GateError("matched string stop absent from jointly decoded IDs")
        return {"matched_stop": matched, "rule": "trim_first_exact_string_stop",
                "decoded_all": decoded_all, "effective_text": decoded_all[:position],
                "effective_ids": ids, "string_stop_position": position}
    raise GateError("matched stop must be null, exact integer, or nonempty string")


def extract_and_analyze(response: dict[str, Any], model: str, prompt_ids: list[int], tokenizer: Any) -> dict[str, Any]:
    if response.get("model") != model:
        raise GateError(f"response model mismatch: {response.get('model')!r}")
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or choices[0].get("index") != 0:
        raise GateError("response must contain exactly choice index zero")
    choice = choices[0]
    if choice.get("prompt_token_ids") != prompt_ids:
        raise GateError("response prompt_token_ids do not exactly echo input_ids")
    meta = choice.get("meta_info")
    if not isinstance(meta, dict):
        raise GateError("choice.meta_info missing")
    triples = meta.get("output_token_logprobs")
    if not isinstance(triples, list):
        raise GateError("meta output_token_logprobs missing")
    ids = []
    for index, entry in enumerate(triples):
        if not isinstance(entry, list) or len(entry) < 2 or not exact_int(entry[1]):
            raise GateError(f"output_token_logprobs[{index}][1] is not an exact integer")
        ids.append(entry[1])
    openai_logs = (choice.get("logprobs") or {}).get("content")
    usage = response.get("usage")
    if not isinstance(openai_logs, list) or not isinstance(usage, dict):
        raise GateError("OpenAI logprobs/usage missing")
    counts = {
        "exact_output_ids": len(ids),
        "meta_output_token_logprobs_length": meta.get("output_token_logprobs_length"),
        "meta_completion_tokens": meta.get("completion_tokens"),
        "usage_completion_tokens": usage.get("completion_tokens"),
        "openai_logprobs_content": len(openai_logs),
    }
    if not all(exact_int(value) for value in counts.values()) or len(set(counts.values())) != 1:
        raise GateError(f"completion count invariant failed: {counts}")
    meta_finish = meta.get("finish_reason")
    if not isinstance(meta_finish, dict) or choice.get("finish_reason") != meta_finish.get("type"):
        raise GateError("choice/meta finish reason mismatch")
    if "matched_stop" in choice and choice.get("matched_stop") != meta_finish.get("matched"):
        raise GateError("choice/meta matched stop mismatch")
    stop = trim_stop(tokenizer, ids, meta_finish.get("matched"))
    message = choice.get("message")
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise GateError("assistant message missing")
    parsed = {
        "content": normalize_channel(message.get("content"), "message.content"),
        "reasoning_content": normalize_channel(message.get("reasoning_content"), "message.reasoning_content"),
    }
    independent = independent_kimi_split(stop["effective_text"])
    comparison = boundary_comparison(independent, parsed)
    finish = choice.get("finish_reason")
    if finish != "stop":
        classification = "inconclusive_finish_reason"
    elif not comparison["accepted"]:
        classification = "parser_inconclusive"
    elif independent["transition"] is None:
        classification = "model_omitted_transition"
    elif not parsed["content"].strip():
        classification = "model_omitted_answer_suffix"
    elif comparison["exact"]:
        classification = "healthy_exact"
    else:
        classification = "healthy_boundary_whitespace"
    return {
        "exact_output_token_ids": ids,
        "exact_output_token_ids_sha256": sha_bytes(canonical_json_bytes(ids)),
        "count_invariant": counts,
        "finish_reason": finish,
        "matched_stop": meta_finish.get("matched"),
        "stop_trim": stop,
        "parsed_channels": parsed,
        "independent_split": independent,
        "parser_comparison": comparison,
        "classification": classification,
        "response_id": response.get("id"),
        "usage": usage,
        "selected_meta_info": {key: value for key, value in meta.items() if key not in {"output_token_logprobs", "input_token_logprobs"}},
    }


def fixture_response(tokenizer: Any, raw: str, *, content: str | None, reasoning: str | None,
                     finish: str = "stop", matched: Any = None, terminal: int | None = None) -> tuple[dict[str, Any], list[int]]:
    ids = tokenizer.encode(raw, add_special_tokens=False)
    if terminal is not None:
        ids.append(terminal)
    prompt_ids = [1, 2, 3]
    return ({"id": "fixture", "model": "fixture-model", "choices": [{"index": 0,
             "message": {"role": "assistant", "content": content, "reasoning_content": reasoning},
             "finish_reason": finish, "matched_stop": matched, "prompt_token_ids": prompt_ids,
             "meta_info": {"finish_reason": {"type": finish, "matched": matched},
                           "completion_tokens": len(ids), "output_token_logprobs_length": len(ids),
                           "output_token_logprobs": [[-0.1, value, "unused"] for value in ids]},
             "logprobs": {"content": [{} for _ in ids]}}],
             "usage": {"completion_tokens": len(ids), "prompt_tokens": len(prompt_ids)}}, prompt_ids)


def run_self_tests(tokenizer: Any) -> dict[str, Any]:
    tests = []
    def check(name: str, expected: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        response, prompt_ids = fixture_response(tokenizer, *args, **kwargs)
        result = extract_and_analyze(response, "fixture-model", prompt_ids, tokenizer)
        if result["classification"] != expected:
            raise GateError(f"fixture {name}: expected {expected}, got {result['classification']}")
        tests.append({"name": name, "classification": expected})
        return result
    # The Kimi tokenizer canonicalizes spaces around its non-special </think>
    # marker.  Include those canonical spaces for the exact-match fixture.
    check("healthy-exact", "healthy_exact", "reason</think>answer", content=" answer", reasoning="reason ")
    check("server-boundary-whitespace", "healthy_boundary_whitespace", "reason </think> answer", content="answer", reasoning="reason")
    check("omitted-transition", "model_omitted_transition", "reason", content=None, reasoning="reason")
    check("omitted-suffix", "model_omitted_answer_suffix", "reason</think>", content=None, reasoning="reason")
    check("conservative-mismatch", "parser_inconclusive", "reason</think>answer", content="different", reasoning="reason")
    check("nonstop", "inconclusive_finish_reason", "reason</think>answer", content="answer", reasoning="reason", finish="length")
    terminal = tokenizer.eos_token_id
    result = check("integer-stop", "healthy_exact", "reason</think>answer", content=" answer", reasoning="reason ", matched=terminal, terminal=terminal)
    if result["stop_trim"]["effective_ids"][-1:] == [terminal]:
        raise GateError("integer stop fixture was not trimmed")
    response, prompt_ids = fixture_response(tokenizer, "reason</think>answer", content="answer", reasoning="reason")
    response["usage"]["completion_tokens"] += 1
    try:
        extract_and_analyze(response, "fixture-model", prompt_ids, tokenizer)
    except GateError:
        tests.append({"name": "count-tamper", "rejected": True})
    else:
        raise GateError("count tamper fixture accepted")
    synthetic = []
    for item in panel_contract()["cases"]:
        synthetic.append({
            "key": item["key"],
            "request_sha256": item["key"],
            "prompt_token_ids_sha256": item["key"],
            "finish_reason": "stop",
            "classification": "healthy_exact",
            "transition": "think_end",
            "content_nonempty": True,
        })
    synthetic_by_key = {item["key"]: item for item in synthetic}
    for canary in CANARIES:
        source = synthetic_by_key[canary.duplicate_of or ""]
        duplicate = synthetic_by_key[canary.key]
        duplicate["request_sha256"] = source["request_sha256"]
        duplicate["prompt_token_ids_sha256"] = source["prompt_token_ids_sha256"]
    policy_pass = evaluate_gate(synthetic)
    if not policy_pass["proceed"]:
        raise GateError("all-healthy synthetic gate did not proceed")
    synthetic[0]["classification"] = "model_omitted_transition"
    synthetic[0]["transition"] = None
    synthetic[0]["content_nonempty"] = False
    policy_incomplete = evaluate_gate(synthetic)
    if policy_incomplete["decision"] != "DO_NOT_PROCEED_BF16_OUTPUT_INCOMPLETE":
        raise GateError("incomplete-output synthetic gate did not fail closed")
    synthetic[0]["classification"] = "parser_inconclusive"
    policy_parser = evaluate_gate(synthetic)
    if policy_parser["decision"] != "DO_NOT_PROCEED_EVIDENCE_INVALID_OR_INCONCLUSIVE":
        raise GateError("parser-inconclusive synthetic gate did not fail evidence closed")
    tests.extend([
        {"name": "all-healthy-gate-policy", "decision": policy_pass["decision"]},
        {"name": "incomplete-output-gate-policy", "decision": policy_incomplete["decision"]},
        {"name": "parser-inconclusive-gate-policy", "decision": policy_parser["decision"]},
    ])
    return {"status": "pass", "tests": tests, "network_calls": 0}


def offline_preflight() -> dict[str, Any]:
    bindings = verify_bindings()
    tokenizer, tokenizer_info = load_tokenizer()
    rows, tiers = read_rows()
    panel = build_panel(rows, tiers)
    tokenization = []
    for item in panel:
        prompt = tiers[item["n"]][item["index"]]["prompt"]
        rendered, ids = local_prompt_ids(tokenizer, prompt)
        tokenization.append({"key": item["key"], "prompt_token_count": len(ids),
                             "prompt_token_ids_sha256": sha_bytes(canonical_json_bytes(ids)),
                             "rendered_prompt_sha256": sha_bytes(rendered.encode())})
    panel_obj = panel_contract()
    request_obj = request_contract()
    return {
        "schema": SCHEMA,
        "status": "pass-offline-sockets-denied",
        "runner_sha256": sha_file(Path(__file__).resolve()),
        "panel_contract_sha256": sha_bytes(canonical_json_bytes(panel_obj)),
        "request_contract_sha256": sha_bytes(canonical_json_bytes(request_obj)),
        "bindings": bindings,
        "tokenizer": tokenizer_info,
        "panel_tokenization": tokenization,
        "panel_tokenization_sha256": sha_bytes(canonical_json_bytes(tokenization)),
        "self_tests": run_self_tests(tokenizer),
        "network_calls": 0,
    }


def seal_offline() -> dict[str, Any]:
    names = ["PANEL_CONTRACT.json", "REQUEST_CONTRACT.json", "OFFLINE_PREFLIGHT.json", "OFFLINE_SHA256SUMS", "_OFFLINE_COMPLETE.json"]
    existing = [name for name in names if (ROOT / name).exists()]
    if existing:
        raise GateError(f"refusing to overwrite offline evidence: {existing}")
    preflight = offline_preflight()
    atomic_json(ROOT / "PANEL_CONTRACT.json", panel_contract())
    atomic_json(ROOT / "REQUEST_CONTRACT.json", request_contract())
    atomic_json(ROOT / "OFFLINE_PREFLIGHT.json", preflight)
    entries = {
        Path(__file__).name: preflight["runner_sha256"],
        "README.md": sha_file(ROOT / "README.md"),
        "PANEL_CONTRACT.json": sha_file(ROOT / "PANEL_CONTRACT.json"),
        "REQUEST_CONTRACT.json": sha_file(ROOT / "REQUEST_CONTRACT.json"),
        "OFFLINE_PREFLIGHT.json": sha_file(ROOT / "OFFLINE_PREFLIGHT.json"),
    }
    atomic_write(ROOT / "OFFLINE_SHA256SUMS", expected_manifest(entries))
    seal = {"schema": "bf16-reference-gate-offline-seal-v1", "status": "complete-offline-no-network",
            "runner_sha256": entries[Path(__file__).name], "panel_contract_sha256": entries["PANEL_CONTRACT.json"],
            "request_contract_sha256": entries["REQUEST_CONTRACT.json"], "offline_preflight_sha256": entries["OFFLINE_PREFLIGHT.json"],
            "manifest_sha256": sha_file(ROOT / "OFFLINE_SHA256SUMS"), "manifested_file_count": len(entries),
            "network_calls": 0, "expected_live_calls": EXPECTED_CALLS}
    atomic_json(ROOT / "_OFFLINE_COMPLETE.json", seal)
    return verify_offline_seal()


def verify_offline_seal() -> dict[str, Any]:
    required = ["PANEL_CONTRACT.json", "REQUEST_CONTRACT.json", "OFFLINE_PREFLIGHT.json", "OFFLINE_SHA256SUMS", "_OFFLINE_COMPLETE.json"]
    if any(not (ROOT / name).is_file() or (ROOT / name).is_symlink() for name in required):
        raise GateError("offline evidence missing or unsafe")
    entries = {Path(__file__).name: sha_file(Path(__file__).resolve()),
               "README.md": sha_file(ROOT / "README.md"),
               "PANEL_CONTRACT.json": sha_file(ROOT / "PANEL_CONTRACT.json"),
               "REQUEST_CONTRACT.json": sha_file(ROOT / "REQUEST_CONTRACT.json"),
               "OFFLINE_PREFLIGHT.json": sha_file(ROOT / "OFFLINE_PREFLIGHT.json")}
    if (ROOT / "OFFLINE_SHA256SUMS").read_bytes() != expected_manifest(entries):
        raise GateError("offline manifest mismatch")
    if read_json(ROOT / "PANEL_CONTRACT.json") != panel_contract() or read_json(ROOT / "REQUEST_CONTRACT.json") != request_contract():
        raise GateError("sealed contracts differ from runner contracts")
    preflight = read_json(ROOT / "OFFLINE_PREFLIGHT.json")
    seal = read_json(ROOT / "_OFFLINE_COMPLETE.json")
    if preflight.get("runner_sha256") != entries[Path(__file__).name] or preflight.get("network_calls") != 0:
        raise GateError("offline preflight semantics mismatch")
    if (seal.get("status") != "complete-offline-no-network" or seal.get("runner_sha256") != entries[Path(__file__).name]
            or seal.get("panel_contract_sha256") != entries["PANEL_CONTRACT.json"]
            or seal.get("request_contract_sha256") != entries["REQUEST_CONTRACT.json"]
            or seal.get("offline_preflight_sha256") != entries["OFFLINE_PREFLIGHT.json"]
            or seal.get("manifest_sha256") != sha_file(ROOT / "OFFLINE_SHA256SUMS")
            or seal.get("manifested_file_count") != len(entries)
            or seal.get("network_calls") != 0 or seal.get("expected_live_calls") != EXPECTED_CALLS):
        raise GateError("offline completion seal semantics mismatch")
    return {"status": "verified", **entries, "offline_manifest_sha256": sha_file(ROOT / "OFFLINE_SHA256SUMS"),
            "offline_seal_sha256": sha_file(ROOT / "_OFFLINE_COMPLETE.json")}


class EndpointClient:
    def __init__(self, endpoint: str, timeout: float):
        parsed = urllib.parse.urlsplit(endpoint)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password:
            raise GateError("endpoint must be an HTTP(S) origin without credentials")
        if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
            raise GateError("endpoint must not contain path, query, or fragment")
        self.scheme, self.host, self.port = parsed.scheme, parsed.hostname or "", parsed.port
        self.origin = f"{parsed.scheme}://{parsed.netloc}".rstrip("/")
        self.timeout = timeout
        self.calls_started = 0

    def chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.calls_started >= EXPECTED_CALLS:
            raise GateError("refusing request beyond frozen 50-call budget")
        connection: http.client.HTTPConnection
        if self.scheme == "https":
            connection = http.client.HTTPSConnection(self.host, self.port, timeout=self.timeout, context=ssl.create_default_context())
        else:
            connection = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        self.calls_started += 1
        try:
            connection.request("POST", "/v1/chat/completions", body=canonical_json_bytes(payload),
                               headers={"Accept": "application/json", "Content-Type": "application/json"})
            response = connection.getresponse()
            raw = response.read()
            headers = {key.lower(): value for key, value in response.getheaders()
                       if key.lower() in {"content-type", "date", "server", "x-request-id", "x-modal-request-id"}}
            try:
                decoded = json.loads(raw)
            except Exception as error:
                decoded = None
                json_error = f"{type(error).__name__}: {error}"
            else:
                json_error = None
            return {"status": response.status, "headers": headers, "raw": raw, "json": decoded, "json_error": json_error}
        finally:
            connection.close()


def evaluate_gate(cases: list[dict[str, Any]]) -> dict[str, Any]:
    classifications: dict[str, int] = {}
    for case in cases:
        classifications[case["classification"]] = classifications.get(case["classification"], 0) + 1
    evidence_checks = {
        "exactly_50_completed": len(cases) == EXPECTED_CALLS,
        "all_finish_stop": all(case["finish_reason"] == "stop" for case in cases),
        "zero_parser_inconclusive": classifications.get("parser_inconclusive", 0) == 0,
        "zero_nonstop_inconclusive": classifications.get("inconclusive_finish_reason", 0) == 0,
    }
    completion_checks = {
        "all_have_reasoning_transition": all(case["transition"] is not None for case in cases),
        "all_have_nonempty_final_content": all(case["content_nonempty"] for case in cases),
    }
    by_key = {case["key"]: case for case in cases}
    canary_checks = {}
    for canary in CANARIES:
        duplicate, source = by_key.get(canary.key), by_key.get(canary.duplicate_of or "")
        canary_checks[canary.key] = bool(duplicate and source and duplicate["request_sha256"] == source["request_sha256"]
                                              and duplicate["prompt_token_ids_sha256"] == source["prompt_token_ids_sha256"])
    evidence_pass = all(evidence_checks.values()) and all(canary_checks.values())
    completion_pass = all(completion_checks.values())
    if not evidence_pass:
        decision = "DO_NOT_PROCEED_EVIDENCE_INVALID_OR_INCONCLUSIVE"
    elif not completion_pass:
        decision = "DO_NOT_PROCEED_BF16_OUTPUT_INCOMPLETE"
    else:
        decision = "PROCEED_TO_OFFICIAL_800_JFBENCH"
    return {"decision": decision, "proceed": decision.startswith("PROCEED_"),
            "evidence_checks": evidence_checks, "completion_checks": completion_checks,
            "canary_checks": canary_checks, "classification_counts": classifications,
            "policy_note": "No statistical threshold: every predeclared integrity and complete-response condition must pass."}


def seal_run(run_dir: Path, result: dict[str, Any], *, success: bool) -> dict[str, Any]:
    result_name = "RESULT.json" if success else "FAILURE.json"
    atomic_json(run_dir / result_name, result)
    excluded = {"SHA256SUMS", "_COMPLETE.json", "_FAILED.json"}
    files = sorted(path for path in run_dir.rglob("*") if path.is_file() and path.name not in excluded)
    entries = {path.relative_to(run_dir).as_posix(): sha_file(path) for path in files}
    atomic_write(run_dir / "SHA256SUMS", expected_manifest(entries))
    seal = {"schema": "bf16-reference-gate-live-seal-v1", "status": "complete" if success else "failed-sealed",
            "runner_sha256": result["runner_sha256"], "chat_calls_started": result["chat_calls_started"],
            "chat_calls_completed": result["chat_calls_completed"], "manifest_sha256": sha_file(run_dir / "SHA256SUMS"),
            "manifested_file_count": len(entries), "success": success}
    atomic_json(run_dir / ("_COMPLETE.json" if success else "_FAILED.json"), seal)
    return seal


@contextlib.contextmanager
def live_lock() -> Iterable[None]:
    descriptor = os.open(ROOT / "runner.lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise GateError("another live gate runner holds runner.lock") from error
        os.ftruncate(descriptor, 0)
        os.write(descriptor, canonical_json_bytes({"pid": os.getpid(), "at": utc_now()}))
        os.fsync(descriptor)
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def run_live(endpoint: str, model: str, timeout: float, reviewed_sha: str) -> dict[str, Any]:
    runner_sha = sha_file(Path(__file__).resolve())
    if reviewed_sha != runner_sha:
        raise GateError(f"reviewed runner SHA mismatch: actual {runner_sha}")
    offline = verify_offline_seal()
    verify_bindings()
    tokenizer, _ = load_tokenizer()
    rows, tiers = read_rows()
    panel = build_panel(rows, tiers)
    run_dir = ROOT / "live-run"
    if run_dir.exists():
        raise GateError("refusing to overwrite live-run")
    ensure_dir(run_dir)
    client = EndpointClient(endpoint, timeout)
    completed = 0
    summaries: list[dict[str, Any]] = []
    judge_rows: list[dict[str, Any]] = []
    try:
        for item in panel:
            case_dir = run_dir / f"{item['ordinal']:02d}-{item['key']}"
            ensure_dir(case_dir)
            row = tiers[item["n"]][item["index"]]
            prompt = row["prompt"]
            rendered, prompt_ids = local_prompt_ids(tokenizer, prompt)
            payload = chat_payload(model, prompt, prompt_ids)
            request_body = canonical_json_bytes(payload)
            request_sha = sha_bytes(request_body)
            atomic_write(case_dir / "request.body", request_body)
            record = {"schema": SCHEMA, "status": "started", "started_at_utc": utc_now(),
                      "case": item, "request_sha256": request_sha, "request": payload,
                      "rendered_prompt_sha256": sha_bytes(rendered.encode()),
                      "prompt_token_ids_sha256": sha_bytes(canonical_json_bytes(prompt_ids)),
                      "calls_started_before": client.calls_started}
            atomic_json(case_dir / "CASE.json", record)
            transport = client.chat(payload)
            atomic_write(case_dir / "response.body", transport["raw"])
            if transport["status"] != 200 or not isinstance(transport["json"], dict):
                raise GateError(f"{item['key']}: HTTP/JSON failure status={transport['status']} error={transport['json_error']}")
            analysis = extract_and_analyze(transport["json"], model, prompt_ids, tokenizer)
            atomic_json(case_dir / "output_token_ids.json", analysis.pop("exact_output_token_ids"))
            record.update({"status": "complete", "completed_at_utc": utc_now(),
                           "calls_started_after": client.calls_started,
                           "transport": {"status": transport["status"], "headers": transport["headers"],
                                         "raw_sha256": sha_bytes(transport["raw"]), "raw_length": len(transport["raw"])},
                           "analysis": analysis})
            atomic_json(case_dir / "CASE.json", record)
            completed += 1
            summaries.append({"ordinal": item["ordinal"], "key": item["key"], "role": item["role"],
                              "n": item["n"], "index": item["index"], "request_sha256": request_sha,
                              "prompt_token_ids_sha256": record["prompt_token_ids_sha256"],
                              "response_sha256": record["transport"]["raw_sha256"],
                              "output_token_ids_sha256": analysis["exact_output_token_ids_sha256"],
                              "finish_reason": analysis["finish_reason"], "classification": analysis["classification"],
                              "transition": analysis["independent_split"]["transition"],
                              "content_nonempty": bool(analysis["parsed_channels"]["content"].strip())})
            judge_rows.append({"schema": "bf16-reference-gate-judge-input-v1", "gate_case": item,
                               "frozen_row": row, "model": model,
                               "response": analysis["parsed_channels"]["content"],
                               "reasoning_content": analysis["parsed_channels"]["reasoning_content"],
                               "response_body_sha256": record["transport"]["raw_sha256"],
                               "output_token_ids_sha256": analysis["exact_output_token_ids_sha256"]})
        if client.calls_started != EXPECTED_CALLS or completed != EXPECTED_CALLS:
            raise GateError(f"call count invariant failed: started={client.calls_started}, completed={completed}")
        judge_bytes = b"".join(canonical_json_bytes(row) for row in judge_rows)
        atomic_write(run_dir / "JUDGE_INPUTS.jsonl", judge_bytes)
        gate = evaluate_gate(summaries)
        result = {"schema": SCHEMA, "status": "complete", "completed_at_utc": utc_now(),
                  "runner_sha256": runner_sha, "panel_contract_sha256": offline["PANEL_CONTRACT.json"],
                  "request_contract_sha256": offline["REQUEST_CONTRACT.json"],
                  "endpoint_origin": client.origin, "model": model,
                  "chat_calls_started": client.calls_started, "chat_calls_completed": completed,
                  "serial_concurrency": 1, "retries": 0, "other_network_calls": 0, "judge_calls": 0,
                  "judge_input_count": len(judge_rows), "judge_inputs_sha256": sha_bytes(judge_bytes),
                  "cases": summaries, "gate": gate}
        seal = seal_run(run_dir, result, success=True)
        return {"result": result, "seal": seal}
    except BaseException as error:
        failure = {"schema": SCHEMA, "status": "failed", "failed_at_utc": utc_now(),
                   "runner_sha256": runner_sha, "endpoint_origin": client.origin, "model": model,
                   "chat_calls_started": client.calls_started, "chat_calls_completed": completed,
                   "retries": 0, "other_network_calls": 0, "judge_calls": 0,
                   "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()}
        with contextlib.suppress(Exception):
            seal_run(run_dir, failure, success=False)
        raise


@contextlib.contextmanager
def sockets_forbidden() -> Iterable[None]:
    original = socket.socket
    def denied(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("offline mode attempted to open a socket")
    socket.socket = denied  # type: ignore[assignment]
    try:
        yield
    finally:
        socket.socket = original  # type: ignore[assignment]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--self-test", action="store_true")
    modes.add_argument("--seal-offline", action="store_true")
    modes.add_argument("--run", action="store_true")
    parser.add_argument("--endpoint", default=os.environ.get("BF16_REFERENCE_ENDPOINT"))
    parser.add_argument("--model", default=os.environ.get("BF16_REFERENCE_MODEL"))
    parser.add_argument("--timeout", type=float, default=7200.0)
    parser.add_argument("--expected-runner-sha256")
    args = parser.parse_args()
    try:
        if args.run:
            if not args.endpoint or not args.model or not args.expected_runner_sha256:
                raise GateError("live run requires endpoint, model, and expected runner SHA")
            if args.timeout <= 0:
                raise GateError("timeout must be positive")
            with live_lock():
                result = run_live(args.endpoint, args.model, args.timeout, args.expected_runner_sha256)
        else:
            if args.endpoint or args.model or args.expected_runner_sha256:
                raise GateError("offline modes reject endpoint/model/live SHA arguments and related environment variables")
            with sockets_forbidden():
                if args.preflight:
                    result = offline_preflight()
                elif args.self_test:
                    verify_bindings()
                    tokenizer, _ = load_tokenizer()
                    result = run_self_tests(tokenizer)
                else:
                    result = seal_offline()
        print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
        return 0
    except BaseException as error:
        if isinstance(error, KeyboardInterrupt):
            print("ERROR: KeyboardInterrupt", file=sys.stderr)
        else:
            print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr)
        return 130 if isinstance(error, KeyboardInterrupt) else 1


if __name__ == "__main__":
    raise SystemExit(main())
