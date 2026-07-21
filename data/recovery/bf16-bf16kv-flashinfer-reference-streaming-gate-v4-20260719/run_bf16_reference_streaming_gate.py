#!/usr/bin/env python3
"""Native-SGLang streaming evidence gate for the clean BF16 reference.

Offline modes deny sockets.  ``--schema-canary`` makes one native ``/generate``
request and writes evidence to a canary-only root.  ``--run`` makes exactly 50
serial native ``/generate`` requests with no retries or helper requests.  Raw
SSE bytes, exact prompt/output IDs, and independent token-channel reconstruction
are retained.  The runner performs no judging.

Transport/schema/evidence defects fail closed.  Normal ``stop`` outputs without
``</think>``, empty public-parser content, and ``length`` finishes are quality
observations; they do not by themselves invalidate otherwise complete evidence.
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
import itertools
import json
import os
from pathlib import Path
import socket
import ssl
import stat
import sys
import tempfile
import traceback
from typing import Any
from typing import Iterable
import urllib.parse

import zstandard


sys.dont_write_bytecode = True
SCHEMA = "bf16-bf16kv-flashinfer-reference-native-streaming-gate-v4"
ROOT = Path(__file__).resolve().parent
FROZEN = Path(
    "/home/ec2-user/code/namazu_quality/jfbench/data/jfbench_frozen_v3_seed42/test.jsonl.zst"
)
FROZEN_SHA256 = "fa28dca73559e5920774c51b448cb2313456e35890a43e4b243c869ce877967b"
ASSET_PARENT = Path(
    "/home/ec2-user/code/namazu_quality/jfbench/data/recovery/"
    "bf16-parser-diag-fp8kv-tokenspeed-20260718T0540Z/"
    "attempt-2-local-tokenizer"
)
ASSETS = ASSET_PARENT / "assets"
OLD_PANEL = Path(
    "/home/ec2-user/code/namazu_quality/jfbench/data/recovery/"
    "bf16-bf16kv-flashinfer-reference-gate-20260719/"
    "attempt-2-reviewed/PANEL_CONTRACT.json"
)
OLD_PANEL_SHA256 = "123e1e89414953f1b85c25f761023332525d22c48eb95cb26ec28f9935401a5c"
SOURCE_ROOT = Path("/home/ec2-user/code/sakana/.worktrees/sglang-namazu-v3/python/sglang")
SGLANG_COMMIT = "d01bd99bf2d8aadb1b7f8c76ed6ca534337cb6c3"
SEALED_V2_CASE_ROOT = Path(
    "/home/ec2-user/code/namazu_quality/jfbench/data/recovery/"
    "bf16-bf16kv-flashinfer-reference-streaming-gate-20260719/live-run"
)
SEALED_V2_CASE_FILES = {
    "01-n2-index041/request.body": (
        "90bc5053c87078ceb8a3f1e33e61d8cb131423cb5d9ee4bed0e5909a3e2ed0c8"
    ),
    "01-n2-index041/response.sse": (
        "1155893a4f00eed00a6b0243fdc2c35379a85f1497db400ba1f5438e340d8082"
    ),
    "SHA256SUMS": "073d3859392345a27ae270eac19bae892a0ad499e5487298a381bed254dd96e9",
    "_FAILED.json": "8da723ba727011dba1bca4a2abf33804f9441c0b80c118f48d91a4a09be0ee49",
}

EXPECTED_CALLS = 50
MAX_NEW_TOKENS = 32_000
TEMPERATURE = 0.6
TOP_P = 0.95
CANARY_PROMPT = (
    "This is a serving-schema canary, not a benchmark question. Think for at most "
    "one short sentence. Then finish thinking and give the final answer exactly as: "
    "CANARY_OK"
)
CANARY_TEMPERATURE = 0.0
CANARY_TOP_P = 1.0
CANARY_MAX_NEW_TOKENS = 512
TIERS = (1, 2, 4, 8)
SELECTION_SALT = "bf16-bf16kv-flashinfer-reference-gate-20260719-v1"
THINK_START_ID = 163606
THINK_END_ID = 163607
TOOL_START_ID = 163595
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
    "srt/entrypoints/http_server.py": "7854f5bec953d0b69874d4220f4982249d24017f2a1225ddd9ea3e5b7ada1d23",
    "srt/entrypoints/openai/serving_chat.py": "3217a5a23dd0388c9506b80f343c584a9261210c0e0571f7071d6f7e3ee58278",
    "srt/managers/detokenizer_manager.py": "410320a5e8ebfe0f2a8f4b17cdc9d7fae78554d23c9c86b44b316a9a24a932ce",
    "srt/managers/io_struct.py": "44f994493e2ba4c70febc368dd1c37ae1d0aaa64e9842ffa5cd03e9066c101eb",
    "srt/managers/schedule_batch.py": "6401a63ff298c67f1c57a04aeb9aefe2e73b70f6390b0650edaaa4eea58dc203",
    "srt/managers/scheduler_components/output_streamer.py": "506d635f40bc84b45daa816a12ac6466d40d1a16bef49a5c9c74d50140454b4b",
    "srt/managers/tokenizer_manager.py": "f7b0f64fc2f46dd0339e3e26f9481ac4b0fdb0ad31d501d925d8cada2bac9da2",
    "srt/parser/reasoning_parser.py": "6e2518a9952af1cf96469d213b800f37363e5c7522e05dcfee625f4f1abad76f",
    "srt/sampling/sampling_params.py": "5ea4af6925bbfd422709110c7fcaf3d6b1b9ff1c16731f35c3f99ce1022183b9",
    "srt/utils/patch_tokenizer.py": "4b518042dc6fc32d6232e49b022c39e84b1410fdcbf60f522a467070031929d8",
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
    Case(
        "canary-duplicate-n2-index041",
        2,
        41,
        242,
        "duplicate_canary",
        "n2-index041",
    ),
    Case(
        "canary-duplicate-n8-index137",
        8,
        137,
        738,
        "duplicate_canary",
        "n8-index137",
    ),
)


class GateError(RuntimeError):
    """Fail-closed contract, transport, schema, or evidence error."""


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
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


def exact_int(value: Any) -> bool:
    return type(value) is int


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.chmod(0o700)


def atomic_write(path: Path, data: bytes) -> None:
    ensure_dir(path.parent)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        path.chmod(0o600)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)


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
    verify_file(OLD_PANEL, OLD_PANEL_SHA256, "sealed predecessor panel")
    assets = {
        name: verify_file(ASSETS / name, digest, f"tokenizer asset {name}")
        for name, digest in ASSET_SHA256.items()
    }
    actual_assets = {
        path.relative_to(ASSETS).as_posix()
        for path in ASSETS.rglob("*")
        if path.is_file() and not path.name.endswith((".pyc", ".pyo"))
    }
    if actual_assets != set(ASSET_SHA256):
        raise GateError(f"tokenizer asset file set changed: {sorted(actual_assets)}")
    manifest = ASSET_PARENT / "ASSET_SHA256SUMS"
    verify_file(manifest, ASSET_MANIFEST_SHA256, "tokenizer asset manifest")
    expected_assets = expected_manifest(
        {f"assets/{name}": digest for name, digest in ASSET_SHA256.items()}
    )
    if manifest.read_bytes() != expected_assets:
        raise GateError("tokenizer asset manifest bytes changed")
    sources = {
        name: verify_file(SOURCE_ROOT / name, digest, f"pinned source {name}")
        for name, digest in SOURCE_SHA256.items()
    }
    sealed_v2_case = {
        name: verify_file(
            SEALED_V2_CASE_ROOT / name,
            digest,
            f"sealed v2 replay evidence {name}",
        )
        for name, digest in SEALED_V2_CASE_FILES.items()
    }
    for name in SEALED_V2_CASE_FILES:
        if stat.S_IMODE((SEALED_V2_CASE_ROOT / name).stat().st_mode) != 0o444:
            raise GateError(f"sealed v2 replay evidence is not read-only: {name}")
    return {
        "frozen_dataset": {"path": str(FROZEN), "sha256": FROZEN_SHA256},
        "predecessor_panel": {
            "path": str(OLD_PANEL),
            "sha256": OLD_PANEL_SHA256,
        },
        "tokenizer_assets": {
            "root": str(ASSETS),
            "manifest_sha256": ASSET_MANIFEST_SHA256,
            "files": assets,
        },
        "sglang": {
            "commit": SGLANG_COMMIT,
            "source_root": str(SOURCE_ROOT),
            "files": sources,
        },
        "sealed_v2_case1_replay": {
            "root": str(SEALED_V2_CASE_ROOT),
            "files": sealed_v2_case,
            "access": "read-only",
        },
    }


def load_tokenizer() -> tuple[Any, dict[str, Any]]:
    versions = {name: importlib.metadata.version(name) for name in DEPENDENCY_VERSIONS}
    if versions != DEPENDENCY_VERSIONS:
        raise GateError(f"tokenizer dependency drift: {versions}")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    parent = str(ASSET_PARENT)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    from assets.tokenization_kimi import TikTokenTokenizer

    tokenizer = TikTokenTokenizer.from_pretrained(ASSETS, local_files_only=True)
    name = f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}"
    if name != "assets.tokenization_kimi.TikTokenTokenizer":
        raise GateError(f"unexpected tokenizer class: {name}")
    marker_ids = {
        key: tokenizer.encode(value, add_special_tokens=False) for key, value in MARKERS.items()
    }
    expected = {
        "think_start": [THINK_START_ID],
        "think_end": [THINK_END_ID],
        "tool_start": [TOOL_START_ID],
    }
    if marker_ids != expected:
        raise GateError(f"marker IDs changed: {marker_ids}")
    return tokenizer, {
        "class": name,
        "dependency_versions": versions,
        "marker_ids": marker_ids,
    }


def read_rows() -> tuple[list[dict[str, Any]], dict[int, list[dict[str, Any]]]]:
    verify_file(FROZEN, FROZEN_SHA256, "frozen dataset")
    with FROZEN.open("rb") as source:
        with zstandard.ZstdDecompressor().stream_reader(source) as reader:
            lines = reader.read().splitlines()
    if len(lines) != 800:
        raise GateError(f"expected 800 frozen rows, got {len(lines)}")
    rows = [json.loads(line) for line in lines]
    tiers = {n: [row for row in rows if len(row.get("constraints", [])) == n] for n in TIERS}
    if {n: len(items) for n, items in tiers.items()} != {
        1: 200,
        2: 200,
        4: 200,
        8: 200,
    }:
        raise GateError("frozen tier cardinalities changed")
    return rows, tiers


def rank_digest(n: int, index: int) -> str:
    return sha_bytes(f"{SELECTION_SALT}\0{n}\0{index}".encode())


def build_panel(
    rows: list[dict[str, Any]], tiers: dict[int, list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    fixed = [*HISTORICAL, *CANARIES]
    selected: list[Case] = []
    excluded = {n: {case.index for case in fixed if case.n == n} for n in TIERS}
    for n in TIERS:
        ranked = sorted(
            ((rank_digest(n, index), index) for index in range(200) if index not in excluded[n]),
            key=lambda pair: (pair[0], pair[1]),
        )
        for _digest, index in ranked[:10]:
            selected.append(
                Case(
                    f"sample-n{n}-index{index:03d}",
                    n,
                    index,
                    rows.index(tiers[n][index]) + 1,
                    "stratified_sample",
                )
            )
    panel: list[dict[str, Any]] = []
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
                "selection_rank_sha256": (
                    rank_digest(case.n, case.index) if case.role == "stratified_sample" else None
                ),
            }
        )
    if len(panel) != EXPECTED_CALLS:
        raise GateError(f"panel cardinality changed: {len(panel)}")
    if len({item["key"] for item in panel}) != EXPECTED_CALLS:
        raise GateError("panel keys are not unique")
    return panel


def panel_contract() -> dict[str, Any]:
    rows, tiers = read_rows()
    contract = {
        "schema": "bf16-reference-gate-panel-v1",
        "frozen_dataset_sha256": FROZEN_SHA256,
        "selection": {
            "salt": SELECTION_SALT,
            "algorithm": (
                "for each tier, SHA256(salt + NUL + n + NUL + "
                "zero-based-tier-index), ascending digest then index"
            ),
            "sample_per_tier": 10,
            "historical_indices_are_excluded_from_stratified_sample": True,
            "sample_overlap_with_historical": False,
        },
        "order": ("8 historical, 2 duplicate canaries, then 10 samples each for n=1,2,4,8"),
        "request_count": EXPECTED_CALLS,
        "cases": build_panel(rows, tiers),
    }
    encoded = canonical_json_bytes(contract)
    if sha_bytes(encoded) != OLD_PANEL_SHA256 or encoded != OLD_PANEL.read_bytes():
        raise GateError("streaming panel is not byte-for-byte identical to sealed panel")
    return contract


def request_contract() -> dict[str, Any]:
    return {
        "schema": "bf16-reference-native-stream-request-v4",
        "request_count": EXPECTED_CALLS,
        "serial_concurrency": 1,
        "retries": 0,
        "network": {
            "gate_only_request": "POST {endpoint-origin}/generate",
            "gate_generate_calls": EXPECTED_CALLS,
            "readiness_calls": 0,
            "model_list_calls": 0,
            "tokenize_calls": 0,
            "detokenize_calls": 0,
            "judge_calls": 0,
        },
        "native_generate": {
            "input": "locally rendered and tokenized exact input_ids; no text field",
            "stream": True,
            "return_prompt_token_ids": True,
            "return_logprob": False,
            "sampling_params": {
                "temperature": TEMPERATURE,
                "top_p": TOP_P,
                "max_new_tokens": MAX_NEW_TOKENS,
                "frequency_penalty": 0.0,
                "presence_penalty": 0.0,
                "repetition_penalty": 1.0,
                "n": 1,
                "skip_special_tokens": False,
                "spaces_between_special_tokens": True,
                "stream_interval": 1,
            },
            "model_seed": None,
        },
        "thinking": {
            "chat_template_kwarg": {"thinking": True},
            "rendered_suffix": "<|im_assistant|>assistant<|im_middle|><think>",
            "transition_ids": {
                "think_start": THINK_START_ID,
                "think_end": THINK_END_ID,
                "tool_start": TOOL_START_ID,
            },
        },
        "stream_integrity": {
            "raw_sse_bytes_retained": True,
            "exact_output_ids": "native output_ids, cumulative or incremental schema validated",
            "prompt_echo": "every SSE JSON event must echo exact local input_ids",
            "completion": "one final finish_reason followed by exactly one terminal [DONE]",
            "transport_or_schema_retry": False,
            "marker_and_stop_authority": (
                "exact output token IDs establish matched-stop removal and the first "
                "think_end/tool_start transition ordering"
            ),
            "presentation_validation": (
                "native final server text must equal the pinned Kimi slow-tokenizer "
                "direct no-kwargs decode of effective output IDs; explicit "
                "spaces_between_special_tokens=false is checked equivalent"
            ),
            "channel_text_authority": (
                "after ID-based transition selection, reasoning/content strings are "
                "sliced from the validated native final server text"
            ),
        },
        "quality_semantics": {
            "public_content": (
                "exact pinned Kimi-K2 nonstream reasoning-parser precedence: if "
                "think_end exists anywhere, content is the suffix after its first "
                "occurrence; otherwise, if tool_start exists, content begins with "
                "that first tool_start; otherwise content is empty"
            ),
            "tool_parser_condition": (
                "official comparison is separate_reasoning=true, tool_choice=none, "
                "tools absent; pinned serving_chat therefore does not invoke the "
                "tool-call parser and raw tool markers remain in public content"
            ),
            "recovered_diagnostic": (
                "public content when non-whitespace; otherwise independently decoded "
                "public reasoning channel, explicitly flagged as fallback"
            ),
            "do_not_fail_integrity_alone": [
                "finish_reason.type=length",
                "normal stop without think_end",
                "empty public-parser content",
                "tool marker/model behavior",
            ],
        },
        "exports_after_positive_integrity_gate": {
            "OPENAI_TOOL_NONE_CONTENT_JUDGE_INPUTS.jsonl": (
                "official-compatible pinned nonstream Kimi-K2 reasoning-parser "
                "content for separate_reasoning=true, tool_choice=none, and no tools; "
                "includes empty strings and untransformed tool markers"
            ),
            "RECOVERED_CHANNEL_DIAGNOSTIC_INPUTS.jsonl": (
                "separately labeled non-official reasoning fallback diagnostic"
            ),
            "judging_performed": False,
        },
        "schema_canary": {
            "calls": 1,
            "root": "schema-canary-live",
            "reused_as_gate_evidence": False,
            "required_positive_verified_seal_before_gate": True,
            "prompt": CANARY_PROMPT,
            "prompt_sha256": sha_bytes(CANARY_PROMPT.encode()),
            "sampling_params": {
                "temperature": CANARY_TEMPERATURE,
                "top_p": CANARY_TOP_P,
                "max_new_tokens": CANARY_MAX_NEW_TOKENS,
                "frequency_penalty": 0.0,
                "presence_penalty": 0.0,
                "repetition_penalty": 1.0,
                "n": 1,
                "skip_special_tokens": False,
                "spaces_between_special_tokens": True,
                "stream_interval": 1,
            },
            "success_assertions": {
                "finish_reason": "stop",
                "exact_effective_output_ids_contain_think_end_163607": True,
                "think_end_has_tokens_on_both_sides": True,
                "transition": "think_end",
                "validated_native_text_equals_pinned_direct_decode": True,
                "generic_special_token_spacing_must_differ": True,
                "parsed_public_final_nonempty": True,
            },
        },
        "model_identity_note": (
            "native /generate does not return a served-model name; --model is an "
            "evidence label and deployment identity must be established separately"
        ),
        "v3_correction_retained": (
            "the pinned Kimi tokenizer is slow, so SGLang detokenizer_manager routes "
            "through decode_without_hf_kwargs and direct tokenizer.decode(token_ids); "
            "the request's spaces_between_special_tokens=true remains unchanged but "
            "must not be used to reconstruct the native presentation string"
        ),
        "v4_correction": (
            "the isolated deterministic schema canary must emit and validate a real "
            "think_end token boundary before the separate official 50-case gate; "
            "canary sampling does not change any gate request"
        ),
    }


def local_prompt_ids(tokenizer: Any, prompt: str) -> tuple[str, list[int]]:
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        tools=None,
        return_dict=False,
        thinking=True,
    )
    expected = (
        f"<|im_user|>user<|im_middle|>{prompt}<|im_end|>"
        "<|im_assistant|>assistant<|im_middle|><think>"
    )
    if rendered != expected:
        raise GateError("local chat-template rendering changed")
    ids = tokenizer.encode(rendered)
    if not ids or not all(exact_int(value) for value in ids):
        raise GateError("local tokenizer returned invalid prompt IDs")
    # TikTokenTokenizer's zero-kwarg path is the exact tiktoken round trip.
    # The generic Transformers decode path can insert configured spacing
    # between adjacent special tokens, which is presentation, not token drift.
    if tokenizer.decode(ids) != rendered:
        raise GateError("local prompt tokenization round-trip failed")
    return rendered, ids


def native_payload(input_ids: list[int], max_new_tokens: int) -> dict[str, Any]:
    return {
        "input_ids": input_ids,
        "sampling_params": {
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "max_new_tokens": max_new_tokens,
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
            "n": 1,
            "skip_special_tokens": False,
            "spaces_between_special_tokens": True,
            "stream_interval": 1,
        },
        "stream": True,
        "return_logprob": False,
        "return_prompt_token_ids": True,
    }


def native_canary_payload(input_ids: list[int]) -> dict[str, Any]:
    """Build the isolated deterministic boundary-canary request.

    This function is deliberately separate from ``native_payload`` so the
    official 50-case request profile remains byte-for-byte explicit and cannot
    accidentally inherit canary sampling.
    """
    return {
        "input_ids": input_ids,
        "sampling_params": {
            "temperature": CANARY_TEMPERATURE,
            "top_p": CANARY_TOP_P,
            "max_new_tokens": CANARY_MAX_NEW_TOKENS,
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
            "n": 1,
            "skip_special_tokens": False,
            "spaces_between_special_tokens": True,
            "stream_interval": 1,
        },
        "stream": True,
        "return_logprob": False,
        "return_prompt_token_ids": True,
    }


def require_positive_canary_prerequisite(evidence: dict[str, Any]) -> None:
    if (
        not isinstance(evidence, dict)
        or evidence.get("status") != "verified-local-tamper-evidence"
        or evidence.get("run") != "schema-canary-live"
        or evidence.get("outcome") != "complete"
        or evidence.get("network_calls") != 0
    ):
        raise GateError("50-case gate requires a positive verified schema-canary seal")


def _parse_sse_events(raw: bytes) -> list[dict[str, Any]]:
    if not raw:
        raise GateError("empty SSE body")
    normalized = raw.replace(b"\r\n", b"\n")
    if b"\r" in normalized:
        raise GateError("SSE body contains unsupported bare CR")
    blocks = normalized.split(b"\n\n")
    if blocks[-1] != b"":
        raise GateError("SSE body did not end at an event boundary")
    blocks.pop()
    if not blocks:
        raise GateError("SSE body contained no events")
    events: list[dict[str, Any]] = []
    done_seen = False
    for ordinal, block in enumerate(blocks, 1):
        if not block or b"\n" in block or not block.startswith(b"data: "):
            raise GateError(f"SSE event {ordinal} is not one canonical data line")
        data = block[6:]
        if data == b"[DONE]":
            if done_seen:
                raise GateError("duplicate terminal [DONE]")
            done_seen = True
            if ordinal != len(blocks):
                raise GateError("SSE event followed terminal [DONE]")
            continue
        if done_seen:
            raise GateError("SSE JSON followed terminal [DONE]")
        try:
            decoded = json.loads(data)
        except Exception as error:
            raise GateError(
                f"SSE event {ordinal} JSON failure: {type(error).__name__}: {error}"
            ) from error
        if not isinstance(decoded, dict):
            raise GateError(f"SSE event {ordinal} is not a JSON object")
        if "error" in decoded:
            raise GateError(f"SSE event {ordinal} returned error: {decoded['error']!r}")
        events.append(decoded)
    if not done_seen:
        raise GateError("SSE stream omitted terminal [DONE]")
    if not events:
        raise GateError("SSE stream had no JSON output events")
    return events


def _stream_mode(events: list[dict[str, Any]]) -> tuple[str, list[int], str]:
    id_chunks: list[list[int]] = []
    text_chunks: list[str] = []
    completion_counts: list[int] = []
    for ordinal, event in enumerate(events, 1):
        ids = event.get("output_ids")
        text = event.get("text")
        meta = event.get("meta_info")
        if (
            not isinstance(ids, list)
            or not all(exact_int(value) and value >= 0 for value in ids)
            or not isinstance(text, str)
            or not isinstance(meta, dict)
            or not exact_int(meta.get("completion_tokens"))
            or meta["completion_tokens"] < 0
        ):
            raise GateError(f"SSE event {ordinal} native schema mismatch")
        id_chunks.append(ids)
        text_chunks.append(text)
        completion_counts.append(meta["completion_tokens"])
    if any(right < left for left, right in itertools.pairwise(completion_counts)):
        raise GateError("SSE completion token counts decreased")
    cumulative_valid = all(
        len(ids) == count for ids, count in zip(id_chunks, completion_counts)
    ) and all(
        id_chunks[index][: len(id_chunks[index - 1])] == id_chunks[index - 1]
        for index in range(1, len(id_chunks))
    )
    running = 0
    incremental_valid = True
    for ids, count in zip(id_chunks, completion_counts):
        running += len(ids)
        if running != count:
            incremental_valid = False
    if cumulative_valid:
        return (
            "single-or-cumulative" if incremental_valid else "cumulative",
            list(id_chunks[-1]),
            text_chunks[-1],
        )
    if incremental_valid:
        return (
            "incremental",
            [token for chunk in id_chunks for token in chunk],
            "".join(text_chunks),
        )
    raise GateError("SSE output IDs are neither valid cumulative nor incremental schema")


def server_presentation_decode(tokenizer: Any, token_ids: list[int]) -> str:
    """Reproduce the pinned Kimi slow-tokenizer detokenizer presentation.

    ``detokenizer_manager`` routes non-fast tokenizers through
    ``decode_without_hf_kwargs``.  For Kimi that calls the tokenizer's direct
    zero-kwarg decode, so the request's generic Transformers spacing flag does
    not control the emitted text.  Keep both equivalent forms checked here so a
    dependency change fails closed.
    """
    direct = tokenizer.decode(token_ids)
    explicit_no_spacing = tokenizer.decode(
        token_ids,
        skip_special_tokens=False,
        spaces_between_special_tokens=False,
    )
    if direct != explicit_no_spacing:
        raise GateError(
            "Kimi direct decode disagrees with explicit no-special-token-spacing decode"
        )
    return direct


def _trim_matched_stop(
    tokenizer: Any, output_ids: list[int], finish: dict[str, Any]
) -> dict[str, Any]:
    finish_type = finish.get("type")
    matched = finish.get("matched")
    if finish_type == "length":
        if matched is not None:
            raise GateError("length finish unexpectedly had a matched stop")
        effective_ids = list(output_ids)
        rule = "length_decode_all"
    elif finish_type == "stop":
        if not exact_int(matched):
            raise GateError("stop finish must expose an exact integer matched token")
        if not output_ids or output_ids[-1] != matched:
            raise GateError("matched stop is not final exact output ID")
        effective_ids = list(output_ids[:-1])
        rule = "remove_exactly_final_integer_stop"
    else:
        raise GateError(f"unsupported finish_reason.type: {finish_type!r}")
    return {
        "finish_type": finish_type,
        "matched": matched,
        "rule": rule,
        "presentation_decode_mode": (
            "pinned_kimi_slow_tokenizer_direct_decode_equivalent_to_"
            "spaces_between_special_tokens_false"
        ),
        "decoded_all": server_presentation_decode(tokenizer, output_ids),
        "effective_ids": effective_ids,
        "effective_text": server_presentation_decode(tokenizer, effective_ids),
    }


def token_channel_split(
    tokenizer: Any,
    effective_ids: list[int],
    validated_server_text: str,
) -> dict[str, Any]:
    """Mirror pinned Kimi-K2 nonstream reasoning-parser precedence by token ID.

    The pinned detector checks for ``think_end`` across the full output before
    considering a tool interruption.  Consequently a tool marker before a later
    ``think_end`` remains in reasoning and the suffix after ``think_end`` is public
    content.  Only when no ``think_end`` exists does the first tool marker begin
    public content.  The official comparison uses ``tool_choice=none`` and no
    tools, so serving_chat does not subsequently invoke its tool-call parser.
    """
    original_effective_ids = list(effective_ids)
    if validated_server_text != server_presentation_decode(tokenizer, original_effective_ids):
        raise GateError("channel split received unvalidated server presentation text")
    stripped_token_count = 0
    while effective_ids and effective_ids[0] == THINK_START_ID:
        effective_ids = effective_ids[1:]
        stripped_token_count += 1
    think_positions = [index for index, token in enumerate(effective_ids) if token == THINK_END_ID]
    tool_positions = [index for index, token in enumerate(effective_ids) if token == TOOL_START_ID]
    think_position = think_positions[0] if think_positions else None
    tool_position = tool_positions[0] if tool_positions else None
    if think_position is not None:
        reasoning_ids = list(effective_ids[:think_position])
        public_content_ids = list(effective_ids[think_position + 1 :])
        transition = "think_end"
    elif tool_position is not None:
        reasoning_ids = list(effective_ids[:tool_position])
        public_content_ids = list(effective_ids[tool_position:])
        transition = "tool_start_without_think_end"
    else:
        reasoning_ids = list(effective_ids)
        public_content_ids = []
        transition = None
    token_reasoning_diagnostic = tokenizer.decode(reasoning_ids)
    token_content_diagnostic = tokenizer.decode(public_content_ids)
    post_think_ids = (
        list(effective_ids[think_position + 1 :]) if think_position is not None else []
    )
    # Exact IDs select the transition and its token position. Text channels are
    # then sliced from the already validated native server presentation; an
    # isolated generic Transformers decode is never substituted for that text.
    leading_think_text = MARKERS["think_start"] * stripped_token_count
    if not validated_server_text.startswith(leading_think_text):
        raise GateError("leading think token IDs disagree with server presentation")
    processed_text = validated_server_text[len(leading_think_text) :]
    public_stripped_think_count = stripped_token_count
    if think_position is not None:
        reasoning_prefix = server_presentation_decode(tokenizer, effective_ids[:think_position])
        transition_prefix = reasoning_prefix + MARKERS["think_end"]
        if not processed_text.startswith(transition_prefix):
            raise GateError("think_end token position disagrees with server presentation")
        reasoning = processed_text[: len(reasoning_prefix)]
        public_content = processed_text[len(transition_prefix) :]
    elif tool_position is not None:
        reasoning_prefix = server_presentation_decode(tokenizer, effective_ids[:tool_position])
        transition_prefix = reasoning_prefix + MARKERS["tool_start"]
        if not processed_text.startswith(transition_prefix):
            raise GateError("tool_start token position disagrees with server presentation")
        reasoning = processed_text[: len(reasoning_prefix)]
        public_content = processed_text[len(reasoning_prefix) :]
    else:
        reasoning = validated_server_text[len(leading_think_text) :]
        public_content = ""
    post_think_content = public_content if think_position is not None else ""
    fallback_used = not bool(public_content.strip())
    recovered = reasoning if fallback_used else public_content
    flags = {
        "missing_think_end": think_position is None,
        "empty_public_content": not bool(public_content.strip()),
        "empty_post_think_content": not bool(post_think_content.strip()),
        "tool_marker_present": bool(tool_positions),
        "tool_marker_before_think_end": bool(
            tool_positions and think_position is not None and tool_positions[0] < think_position
        ),
        "tool_marker_after_think_end": bool(
            think_position is not None
            and any(position > think_position for position in tool_positions)
        ),
        "tool_interrupt_without_think_end": bool(
            think_position is None and tool_position is not None
        ),
        "multiple_think_end_markers": len(think_positions) > 1,
        "recovered_reasoning_fallback_used": fallback_used,
        "tool_call_parser_applied": False,
        "tool_call_parser_disabled_by_contract": True,
    }
    return {
        "transition": transition,
        "think_end_position": think_position,
        "tool_start_position": tool_position,
        "stripped_leading_think_token_count": stripped_token_count,
        "public_parser_stripped_leading_think_count": public_stripped_think_count,
        "channel_text_authority": "validated_native_final_server_text",
        "reasoning_token_ids": reasoning_ids,
        "public_content_token_ids": public_content_ids,
        "post_think_content_token_ids": post_think_ids,
        "public_reasoning_content": reasoning,
        "public_content": public_content,
        "post_think_content_diagnostic": post_think_content,
        "reasoning_token_decode_diagnostic": token_reasoning_diagnostic,
        "public_content_token_decode_diagnostic": token_content_diagnostic,
        "recovered_diagnostic_content": recovered,
        "quality_flags": flags,
    }


def analyze_stream(raw: bytes, prompt_ids: list[int], tokenizer: Any) -> dict[str, Any]:
    events = _parse_sse_events(raw)
    request_ids: set[str] = set()
    finish_events: list[tuple[int, dict[str, Any]]] = []
    for ordinal, event in enumerate(events, 1):
        if event.get("prompt_token_ids") != prompt_ids:
            raise GateError(f"SSE event {ordinal} prompt IDs did not exactly echo input_ids")
        meta = event.get("meta_info")
        if not isinstance(meta, dict):
            raise GateError(f"SSE event {ordinal} meta_info missing")
        rid = meta.get("id")
        if not isinstance(rid, str) or not rid:
            raise GateError(f"SSE event {ordinal} request id missing")
        request_ids.add(rid)
        if meta.get("prompt_tokens") != len(prompt_ids):
            raise GateError(f"SSE event {ordinal} prompt token count mismatch")
        finish = meta.get("finish_reason")
        if finish is not None:
            if not isinstance(finish, dict):
                raise GateError(f"SSE event {ordinal} finish_reason is not an object")
            finish_events.append((ordinal, finish))
    if len(request_ids) != 1:
        raise GateError(f"SSE request IDs changed: {sorted(request_ids)}")
    if len(finish_events) != 1 or finish_events[0][0] != len(events):
        raise GateError(f"expected one final finish_reason event, got {finish_events}")
    mode, output_ids, server_text = _stream_mode(events)
    final_meta = events[-1]["meta_info"]
    if final_meta["completion_tokens"] != len(output_ids):
        raise GateError("final completion_tokens/output_ids mismatch")
    stop_trim = _trim_matched_stop(tokenizer, output_ids, finish_events[0][1])
    if server_text != stop_trim["effective_text"]:
        raise GateError("server final text disagrees with pinned Kimi server-presentation decode")
    split = token_channel_split(tokenizer, stop_trim["effective_ids"], server_text)
    return {
        "sse_event_count": len(events),
        "request_id": next(iter(request_ids)),
        "stream_output_mode": mode,
        "finish_reason": finish_events[0][1],
        "prompt_tokens": len(prompt_ids),
        "completion_tokens": len(output_ids),
        "output_token_ids": output_ids,
        "output_token_ids_sha256": sha_bytes(canonical_json_bytes(output_ids)),
        "server_text": server_text,
        "server_text_sha256": sha_bytes(server_text.encode()),
        "stop_trim": stop_trim,
        "token_channels": split,
    }


def run_self_tests(tokenizer: Any) -> dict[str, Any]:
    tests: list[dict[str, Any]] = []

    canary_rendered, canary_prompt_ids = local_prompt_ids(tokenizer, CANARY_PROMPT)
    canary_request = native_canary_payload(canary_prompt_ids)
    gate_request = native_payload(canary_prompt_ids, MAX_NEW_TOKENS)
    canary_sampling = canary_request["sampling_params"]
    gate_sampling = gate_request["sampling_params"]
    contract_canary = request_contract()["schema_canary"]
    if (
        not canary_rendered.endswith(
            "<|im_assistant|>assistant<|im_middle|><think>"
        )
        or contract_canary["prompt_sha256"] != sha_bytes(CANARY_PROMPT.encode())
        or contract_canary["required_positive_verified_seal_before_gate"] is not True
        or canary_sampling != contract_canary["sampling_params"]
        or canary_sampling["temperature"] != 0.0
        or canary_sampling["top_p"] != 1.0
        or canary_sampling["max_new_tokens"] != 512
        or gate_sampling["temperature"] != TEMPERATURE
        or gate_sampling["top_p"] != TOP_P
        or gate_sampling["max_new_tokens"] != MAX_NEW_TOKENS
        or canary_sampling == gate_sampling
        or "seed" in canary_request
        or "rid" in canary_request
        or "seed" in gate_request
        or "rid" in gate_request
    ):
        raise GateError("isolated canary/gate request-profile contract fixture failed")
    tests.append(
        {
            "name": "isolated-deterministic-canary-does-not-alter-official-gate-profile",
            "status": "pass",
            "canary_prompt_sha256": sha_bytes(CANARY_PROMPT.encode()),
        }
    )

    require_positive_canary_prerequisite(
        {
            "status": "verified-local-tamper-evidence",
            "run": "schema-canary-live",
            "outcome": "complete",
            "network_calls": 0,
        }
    )
    try:
        require_positive_canary_prerequisite(
            {
                "status": "verified-local-tamper-evidence",
                "run": "schema-canary-live",
                "outcome": "failed-sealed",
                "network_calls": 0,
            }
        )
    except GateError:
        pass
    else:
        raise GateError("negative canary prerequisite did not prevent gate eligibility")
    tests.append(
        {
            "name": "gate-requires-positive-verified-canary-prerequisite",
            "status": "pass",
        }
    )

    def event(ids: list[int], finish: dict[str, Any] | None = None) -> dict[str, Any]:
        effective = ids[:-1] if finish and finish.get("type") == "stop" else ids
        return {
            "text": server_presentation_decode(tokenizer, effective),
            "output_ids": ids,
            "prompt_token_ids": [11, 12],
            "meta_info": {
                "id": "fixture",
                "finish_reason": finish,
                "prompt_tokens": 2,
                "completion_tokens": len(ids),
            },
        }

    healthy_ids = [
        *tokenizer.encode("reason", add_special_tokens=False),
        THINK_END_ID,
        *tokenizer.encode("answer", add_special_tokens=False),
        163609,
    ]
    healthy_event = event(healthy_ids, {"type": "stop", "matched": 163609})
    healthy_raw = b"data: " + canonical_json_bytes(healthy_event).rstrip(b"\n")
    healthy_raw += b"\n\ndata: [DONE]\n\n"
    healthy = analyze_stream(healthy_raw, [11, 12], tokenizer)
    healthy_public = healthy["stop_trim"]["effective_text"].split(MARKERS["think_end"], 1)[1]
    if (
        healthy["token_channels"]["public_content"] != healthy_public
        or healthy_public.strip() != "answer"
    ):
        raise GateError("healthy reconstruction fixture failed")
    tests.append({"name": "healthy-stop-reconstruction", "status": "pass"})

    adjacent_think_text = server_presentation_decode(tokenizer, healthy_ids[:-1])
    generic_spaced_think_text = tokenizer.decode(
        healthy_ids[:-1],
        skip_special_tokens=False,
        spaces_between_special_tokens=True,
    )
    if (
        adjacent_think_text != f"reason{MARKERS['think_end']}answer"
        or healthy["token_channels"]["public_content"] != "answer"
        or generic_spaced_think_text == adjacent_think_text
    ):
        raise GateError("adjacent think-end server-presentation fixture failed")
    tests.append(
        {
            "name": "adjacent-think-end-server-presentation-no-injected-whitespace",
            "status": "pass",
        }
    )

    canary_boundary = validate_schema_canary_boundary(
        tokenizer,
        healthy["stop_trim"]["effective_ids"],
        healthy,
        healthy["token_channels"]["public_content"],
    )
    if (
        canary_boundary["status"] != "pass-exact-think-end-boundary"
        or canary_boundary["think_end_token_id"] != THINK_END_ID
        or not canary_boundary["public_final_nonempty"]
        or not canary_boundary["generic_special_token_spacing_differs"]
    ):
        raise GateError("positive live-canary boundary guard fixture failed")
    tests.append(
        {
            "name": "live-canary-guard-requires-real-think-end-presentation-boundary",
            "status": "pass",
        }
    )

    end_boundary_ids = [
        *tokenizer.encode("reason", add_special_tokens=False),
        THINK_END_ID,
        163609,
    ]
    end_boundary_event = event(
        end_boundary_ids,
        {"type": "stop", "matched": 163609},
    )
    end_boundary_raw = b"data: " + canonical_json_bytes(end_boundary_event).rstrip(b"\n")
    end_boundary_raw += b"\n\ndata: [DONE]\n\n"
    end_boundary = analyze_stream(end_boundary_raw, [11, 12], tokenizer)
    try:
        validate_schema_canary_boundary(
            tokenizer,
            end_boundary["stop_trim"]["effective_ids"],
            end_boundary,
            end_boundary["token_channels"]["public_content"],
        )
    except GateError:
        pass
    else:
        raise GateError("terminal think-end canary boundary fixture did not fail closed")
    tests.append(
        {
            "name": "live-canary-guard-rejects-think-end-without-public-side-token",
            "status": "pass",
        }
    )

    missing_ids = [
        *tokenizer.encode("reason only", add_special_tokens=False),
        163609,
    ]
    missing_event = event(missing_ids, {"type": "stop", "matched": 163609})
    missing_raw = b"data: " + canonical_json_bytes(missing_event).rstrip(b"\n")
    missing_raw += b"\n\ndata: [DONE]\n\n"
    missing = analyze_stream(missing_raw, [11, 12], tokenizer)
    flags = missing["token_channels"]["quality_flags"]
    if (
        missing["token_channels"]["public_content"] != ""
        or not flags["missing_think_end"]
        or not flags["recovered_reasoning_fallback_used"]
    ):
        raise GateError("missing-transition quality fixture failed")
    tests.append({"name": "missing-transition-is-quality-observation", "status": "pass"})

    try:
        validate_schema_canary_boundary(
            tokenizer,
            missing["stop_trim"]["effective_ids"],
            missing,
            missing["token_channels"]["public_content"],
        )
    except GateError:
        pass
    else:
        raise GateError("missing-transition canary guard did not fail closed")
    tests.append(
        {
            "name": "live-canary-guard-rejects-missing-think-end",
            "status": "pass",
        }
    )

    def analyze_finished_ids(ids: list[int]) -> dict[str, Any]:
        with_stop = [*ids, 163609]
        output_event = event(with_stop, {"type": "stop", "matched": 163609})
        raw = b"data: " + canonical_json_bytes(output_event).rstrip(b"\n")
        raw += b"\n\ndata: [DONE]\n\n"
        return analyze_stream(raw, [11, 12], tokenizer)

    tool_before_ids = [
        *tokenizer.encode("reason", add_special_tokens=False),
        TOOL_START_ID,
        *tokenizer.encode("toolish", add_special_tokens=False),
        THINK_END_ID,
        *tokenizer.encode("answer", add_special_tokens=False),
    ]
    tool_before = analyze_finished_ids(tool_before_ids)["token_channels"]
    tool_before_text = server_presentation_decode(tokenizer, tool_before_ids)
    expected_tool_before_reasoning, expected_tool_before_content = tool_before_text.split(
        MARKERS["think_end"], 1
    )
    if (
        tool_before["transition"] != "think_end"
        or tool_before["public_content"] != expected_tool_before_content
        or expected_tool_before_content.strip() != "answer"
        or tool_before["public_reasoning_content"] != expected_tool_before_reasoning
        or not tool_before["quality_flags"]["tool_marker_before_think_end"]
    ):
        raise GateError("tool-before-think-end public-parser precedence fixture failed")
    tests.append({"name": "tool-before-think-end-think-end-precedence", "status": "pass"})

    tool_after_content_ids = [
        *tokenizer.encode("answer", add_special_tokens=False),
        TOOL_START_ID,
        *tokenizer.encode("raw-tool-tail", add_special_tokens=False),
    ]
    tool_after_ids = [
        *tokenizer.encode("reason", add_special_tokens=False),
        THINK_END_ID,
        *tool_after_content_ids,
    ]
    tool_after = analyze_finished_ids(tool_after_ids)["token_channels"]
    tool_after_text = server_presentation_decode(tokenizer, tool_after_ids)
    expected_tool_after_content = tool_after_text.split(MARKERS["think_end"], 1)[1]
    if (
        tool_after["public_content"] != expected_tool_after_content
        or not tool_after["quality_flags"]["tool_marker_after_think_end"]
        or tool_after["quality_flags"]["tool_call_parser_applied"]
        or not tool_after["quality_flags"]["tool_call_parser_disabled_by_contract"]
    ):
        raise GateError("tool-after-think-end tool-choice-none fixture failed")
    tests.append({"name": "tool-after-think-end-remains-public-content", "status": "pass"})

    tool_interrupt_ids = [
        *tokenizer.encode("reason", add_special_tokens=False),
        TOOL_START_ID,
        *tokenizer.encode("raw-tool-tail", add_special_tokens=False),
    ]
    tool_interrupt = analyze_finished_ids(tool_interrupt_ids)["token_channels"]
    tool_interrupt_text = server_presentation_decode(tokenizer, tool_interrupt_ids)
    expected_tool_interrupt = tool_interrupt_text[
        tool_interrupt_text.index(MARKERS["tool_start"]) :
    ]
    if (
        tool_interrupt["transition"] != "tool_start_without_think_end"
        or tool_interrupt["public_content"] != expected_tool_interrupt
        or not tool_interrupt["quality_flags"]["tool_interrupt_without_think_end"]
    ):
        raise GateError("tool interruption without think-end fixture failed")
    tests.append({"name": "tool-without-think-end-begins-public-content", "status": "pass"})

    generic_spaced_tool_text = tokenizer.decode(
        tool_interrupt_ids,
        skip_special_tokens=False,
        spaces_between_special_tokens=True,
    )
    expected_adjacent_tool = f"reason{MARKERS['tool_start']}raw-tool-tail"
    if (
        tool_interrupt_text != expected_adjacent_tool
        or tool_interrupt["public_content"] != f"{MARKERS['tool_start']}raw-tool-tail"
        or generic_spaced_tool_text == tool_interrupt_text
    ):
        raise GateError("adjacent tool-boundary server-presentation fixture failed")
    tests.append(
        {
            "name": "adjacent-tool-boundary-server-presentation-no-injected-whitespace",
            "status": "pass",
        }
    )

    mixed_ids = [
        *tokenizer.encode("reason", add_special_tokens=False),
        TOOL_START_ID,
        *tokenizer.encode("pre-end-tool", add_special_tokens=False),
        THINK_END_ID,
        *tokenizer.encode("answer", add_special_tokens=False),
        TOOL_START_ID,
        *tokenizer.encode("post-end-tool", add_special_tokens=False),
    ]
    mixed = analyze_finished_ids(mixed_ids)["token_channels"]
    mixed_text = server_presentation_decode(tokenizer, mixed_ids)
    mixed_expected = mixed_text.split(MARKERS["think_end"], 1)[1]
    if (
        mixed["transition"] != "think_end"
        or mixed["public_content"] != mixed_expected
        or not mixed["quality_flags"]["tool_marker_before_think_end"]
        or not mixed["quality_flags"]["tool_marker_after_think_end"]
    ):
        raise GateError("mixed tool/think ordering fixture failed")
    tests.append({"name": "mixed-tool-ordering-first-think-end-wins", "status": "pass"})

    length_ids = tokenizer.encode("unfinished", add_special_tokens=False)
    length_event = event(length_ids, {"type": "length", "matched": None})
    length_raw = b"data: " + canonical_json_bytes(length_event).rstrip(b"\n")
    length_raw += b"\n\ndata: [DONE]\n\n"
    length = analyze_stream(length_raw, [11, 12], tokenizer)
    if length["finish_reason"]["type"] != "length":
        raise GateError("length quality fixture failed")
    tests.append({"name": "length-is-quality-observation", "status": "pass"})

    first_ids = tokenizer.encode("r", add_special_tokens=False)
    final_ids = [
        *first_ids,
        THINK_END_ID,
        *tokenizer.encode("a", add_special_tokens=False),
        163609,
    ]
    first = event(first_ids)
    final = event(final_ids, {"type": "stop", "matched": 163609})
    cumulative_raw = b"data: " + canonical_json_bytes(first).rstrip(b"\n") + b"\n\n"
    cumulative_raw += b"data: " + canonical_json_bytes(final).rstrip(b"\n")
    cumulative_raw += b"\n\ndata: [DONE]\n\n"
    cumulative = analyze_stream(cumulative_raw, [11, 12], tokenizer)
    if cumulative["stream_output_mode"] != "cumulative":
        raise GateError("cumulative stream fixture failed")
    tests.append({"name": "cumulative-native-schema", "status": "pass"})

    full_server_text = server_presentation_decode(tokenizer, final_ids[:-1])
    first_server_text = server_presentation_decode(tokenizer, first_ids)
    incremental_first = event(first_ids)
    incremental_final = event(final_ids[len(first_ids) :], {"type": "stop", "matched": 163609})
    incremental_final["text"] = full_server_text[len(first_server_text) :]
    incremental_final["meta_info"]["completion_tokens"] = len(final_ids)
    incremental_raw = b"data: " + canonical_json_bytes(incremental_first).rstrip(b"\n") + b"\n\n"
    incremental_raw += (
        b"data: " + canonical_json_bytes(incremental_final).rstrip(b"\n") + b"\n\ndata: [DONE]\n\n"
    )
    incremental = analyze_stream(incremental_raw, [11, 12], tokenizer)
    if incremental["stream_output_mode"] != "incremental":
        raise GateError("incremental stream fixture failed")
    tests.append({"name": "incremental-native-schema", "status": "pass"})

    malformed = b"data: " + canonical_json_bytes(healthy_event).rstrip(b"\n") + b"\n\n"
    try:
        analyze_stream(malformed, [11, 12], tokenizer)
    except GateError:
        pass
    else:
        raise GateError("missing-DONE fixture did not fail closed")
    tests.append({"name": "missing-done-fails-closed", "status": "pass"})

    bad_echo = json.loads(json.dumps(healthy_event))
    bad_echo["prompt_token_ids"] = [99]
    bad_raw = b"data: " + canonical_json_bytes(bad_echo).rstrip(b"\n")
    bad_raw += b"\n\ndata: [DONE]\n\n"
    try:
        analyze_stream(bad_raw, [11, 12], tokenizer)
    except GateError:
        pass
    else:
        raise GateError("bad prompt echo fixture did not fail closed")
    tests.append({"name": "prompt-echo-mismatch-fails-closed", "status": "pass"})

    for name, digest in SEALED_V2_CASE_FILES.items():
        replay_path = SEALED_V2_CASE_ROOT / name
        verify_file(replay_path, digest, f"sealed v2 replay evidence {name}")
        if stat.S_IMODE(replay_path.stat().st_mode) != 0o444:
            raise GateError(f"sealed v2 replay evidence is not read-only: {name}")
    replay_request = read_json(SEALED_V2_CASE_ROOT / "01-n2-index041/request.body")
    replay_prompt_ids = replay_request.get("input_ids")
    if (
        not isinstance(replay_prompt_ids, list)
        or not replay_prompt_ids
        or not all(exact_int(value) for value in replay_prompt_ids)
    ):
        raise GateError("sealed v2 replay request has invalid input_ids")
    replay_raw = (SEALED_V2_CASE_ROOT / "01-n2-index041/response.sse").read_bytes()
    replay = analyze_stream(replay_raw, replay_prompt_ids, tokenizer)
    replay_effective_ids = replay["stop_trim"]["effective_ids"]
    replay_server_text = replay["server_text"]
    replay_spaced_text = tokenizer.decode(
        replay_effective_ids,
        skip_special_tokens=False,
        spaces_between_special_tokens=True,
    )
    replay_public = replay["token_channels"]["public_content"]
    if (
        replay_server_text != server_presentation_decode(tokenizer, replay_effective_ids)
        or replay_server_text == replay_spaced_text
        or not replay_public.startswith("```json")
        or replay["token_channels"]["channel_text_authority"]
        != "validated_native_final_server_text"
        or replay["finish_reason"] != {"type": "stop", "matched": 163586}
    ):
        raise GateError("sealed v2 case-1 server-presentation replay failed")
    tests.append(
        {
            "name": "sealed-v2-case1-read-only-sse-presentation-replay",
            "status": "pass",
            "response_sse_sha256": SEALED_V2_CASE_FILES["01-n2-index041/response.sse"],
        }
    )

    return {"status": "pass", "tests": tests, "network_calls": 0}


def offline_preflight() -> dict[str, Any]:
    bindings = verify_bindings()
    tokenizer, tokenizer_info = load_tokenizer()
    rows, tiers = read_rows()
    panel = build_panel(rows, tiers)
    panel_obj = panel_contract()
    request_obj = request_contract()
    tokenization: list[dict[str, Any]] = []
    for item in panel:
        prompt = tiers[item["n"]][item["index"]]["prompt"]
        rendered, ids = local_prompt_ids(tokenizer, prompt)
        tokenization.append(
            {
                "key": item["key"],
                "prompt_token_count": len(ids),
                "prompt_token_ids_sha256": sha_bytes(canonical_json_bytes(ids)),
                "rendered_prompt_sha256": sha_bytes(rendered.encode()),
            }
        )
    canary_rendered, canary_ids = local_prompt_ids(tokenizer, CANARY_PROMPT)
    canary_payload = native_canary_payload(canary_ids)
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
        "schema_canary_offline_binding": {
            "prompt_sha256": sha_bytes(CANARY_PROMPT.encode()),
            "rendered_prompt_sha256": sha_bytes(canary_rendered.encode()),
            "prompt_token_count": len(canary_ids),
            "prompt_token_ids_sha256": sha_bytes(canonical_json_bytes(canary_ids)),
            "request_body_sha256": sha_bytes(canonical_json_bytes(canary_payload)),
            "sampling_params": canary_payload["sampling_params"],
            "network_calls": 0,
        },
        "self_tests": run_self_tests(tokenizer),
        "network_calls": 0,
    }


def seal_offline() -> dict[str, Any]:
    names = [
        "PANEL_CONTRACT.json",
        "REQUEST_CONTRACT.json",
        "OFFLINE_PREFLIGHT.json",
        "OFFLINE_SHA256SUMS",
        "_OFFLINE_COMPLETE.json",
    ]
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
    seal = {
        "schema": "bf16-reference-native-streaming-gate-offline-seal-v4",
        "status": "complete-offline-no-network",
        "runner_sha256": entries[Path(__file__).name],
        "panel_contract_sha256": entries["PANEL_CONTRACT.json"],
        "request_contract_sha256": entries["REQUEST_CONTRACT.json"],
        "offline_preflight_sha256": entries["OFFLINE_PREFLIGHT.json"],
        "manifest_sha256": sha_file(ROOT / "OFFLINE_SHA256SUMS"),
        "manifested_file_count": len(entries),
        "network_calls": 0,
        "expected_gate_calls": EXPECTED_CALLS,
    }
    atomic_json(ROOT / "_OFFLINE_COMPLETE.json", seal)
    return verify_offline_seal()


def verify_offline_seal() -> dict[str, Any]:
    required = [
        "PANEL_CONTRACT.json",
        "REQUEST_CONTRACT.json",
        "OFFLINE_PREFLIGHT.json",
        "OFFLINE_SHA256SUMS",
        "_OFFLINE_COMPLETE.json",
    ]
    if any(not (ROOT / name).is_file() or (ROOT / name).is_symlink() for name in required):
        raise GateError("offline evidence missing or unsafe")
    entries = {
        Path(__file__).name: sha_file(Path(__file__).resolve()),
        "README.md": sha_file(ROOT / "README.md"),
        "PANEL_CONTRACT.json": sha_file(ROOT / "PANEL_CONTRACT.json"),
        "REQUEST_CONTRACT.json": sha_file(ROOT / "REQUEST_CONTRACT.json"),
        "OFFLINE_PREFLIGHT.json": sha_file(ROOT / "OFFLINE_PREFLIGHT.json"),
    }
    if (ROOT / "OFFLINE_SHA256SUMS").read_bytes() != expected_manifest(entries):
        raise GateError("offline manifest mismatch")
    if (ROOT / "PANEL_CONTRACT.json").read_bytes() != OLD_PANEL.read_bytes():
        raise GateError("sealed streaming panel is not byte-identical to predecessor")
    if read_json(ROOT / "PANEL_CONTRACT.json") != panel_contract():
        raise GateError("sealed panel differs from runner contract")
    if read_json(ROOT / "REQUEST_CONTRACT.json") != request_contract():
        raise GateError("sealed request contract differs from runner contract")
    preflight = read_json(ROOT / "OFFLINE_PREFLIGHT.json")
    seal = read_json(ROOT / "_OFFLINE_COMPLETE.json")
    if preflight.get("runner_sha256") != entries[Path(__file__).name]:
        raise GateError("offline preflight runner binding mismatch")
    if preflight.get("network_calls") != 0:
        raise GateError("offline preflight claims network calls")
    if (
        seal.get("status") != "complete-offline-no-network"
        or seal.get("runner_sha256") != entries[Path(__file__).name]
        or seal.get("panel_contract_sha256") != entries["PANEL_CONTRACT.json"]
        or seal.get("request_contract_sha256") != entries["REQUEST_CONTRACT.json"]
        or seal.get("offline_preflight_sha256") != entries["OFFLINE_PREFLIGHT.json"]
        or seal.get("manifest_sha256") != sha_file(ROOT / "OFFLINE_SHA256SUMS")
        or seal.get("manifested_file_count") != len(entries)
        or seal.get("network_calls") != 0
        or seal.get("expected_gate_calls") != EXPECTED_CALLS
    ):
        raise GateError("offline completion seal semantics mismatch")
    return {
        "status": "verified",
        **entries,
        "offline_manifest_sha256": sha_file(ROOT / "OFFLINE_SHA256SUMS"),
        "offline_seal_sha256": sha_file(ROOT / "_OFFLINE_COMPLETE.json"),
    }


class EndpointClient:
    def __init__(self, endpoint: str, timeout: float, call_limit: int):
        parsed = urllib.parse.urlsplit(endpoint)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.netloc
            or parsed.username
            or parsed.password
        ):
            raise GateError("endpoint must be an HTTP(S) origin without credentials")
        if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
            raise GateError("endpoint must not contain path, query, or fragment")
        self.scheme = parsed.scheme
        self.host = parsed.hostname or ""
        self.port = parsed.port
        self.origin = f"{parsed.scheme}://{parsed.netloc}".rstrip("/")
        self.timeout = timeout
        self.call_limit = call_limit
        self.calls_started = 0

    def stream(self, payload: dict[str, Any], raw_path: Path) -> dict[str, Any]:
        if self.calls_started >= self.call_limit:
            raise GateError("refusing native request beyond frozen call budget")
        connection: http.client.HTTPConnection
        if self.scheme == "https":
            connection = http.client.HTTPSConnection(
                self.host,
                self.port,
                timeout=self.timeout,
                context=ssl.create_default_context(),
            )
        else:
            connection = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        self.calls_started += 1
        descriptor, temporary = tempfile.mkstemp(prefix=f".{raw_path.name}.", dir=raw_path.parent)
        status: int | None = None
        headers: dict[str, str] = {}
        try:
            os.fchmod(descriptor, 0o600)
            incomplete_error: http.client.IncompleteRead | None = None
            with os.fdopen(descriptor, "wb") as sink:
                connection.request(
                    "POST",
                    "/generate",
                    body=canonical_json_bytes(payload),
                    headers={
                        "Accept": "text/event-stream",
                        "Content-Type": "application/json",
                    },
                )
                response = connection.getresponse()
                status = response.status
                headers = {
                    key.lower(): value
                    for key, value in response.getheaders()
                    if key.lower()
                    in {
                        "content-type",
                        "date",
                        "server",
                        "x-request-id",
                        "x-modal-request-id",
                    }
                }
                try:
                    while True:
                        chunk = response.read1(64 * 1024)
                        if not chunk:
                            break
                        sink.write(chunk)
                        sink.flush()
                except http.client.IncompleteRead as error:
                    incomplete_error = error
                    if error.partial:
                        sink.write(error.partial)
                        sink.flush()
                os.fsync(sink.fileno())
            os.replace(temporary, raw_path)
            raw_path.chmod(0o600)
            if incomplete_error is not None:
                raise GateError(
                    f"incomplete HTTP streaming body after {raw_path.stat().st_size} bytes"
                ) from incomplete_error
            return {"status": status, "headers": headers}
        finally:
            connection.close()
            with contextlib.suppress(OSError):
                os.close(descriptor)
            with contextlib.suppress(FileNotFoundError):
                os.unlink(temporary)


def evaluate_integrity(cases: list[dict[str, Any]]) -> dict[str, Any]:
    if len(cases) != EXPECTED_CALLS:
        raise GateError(f"integrity evaluation expected 50 cases, got {len(cases)}")
    if [case.get("ordinal") for case in cases] != list(range(1, EXPECTED_CALLS + 1)):
        raise GateError("completed case order changed")
    by_key = {case["key"]: case for case in cases}
    if len(by_key) != EXPECTED_CALLS:
        raise GateError("completed case keys are not unique")
    canaries: dict[str, bool] = {}
    for canary in CANARIES:
        duplicate = by_key.get(canary.key)
        source = by_key.get(canary.duplicate_of or "")
        canaries[canary.key] = bool(
            duplicate
            and source
            and duplicate["request_sha256"] == source["request_sha256"]
            and duplicate["prompt_token_ids_sha256"] == source["prompt_token_ids_sha256"]
        )
    quality_counts = {
        "finish_stop": sum(case["finish_type"] == "stop" for case in cases),
        "finish_length": sum(case["finish_type"] == "length" for case in cases),
        "missing_think_end": sum(case["missing_think_end"] for case in cases),
        "empty_public_content": sum(case["empty_public_content"] for case in cases),
        "empty_post_think_content": sum(case["empty_post_think_content"] for case in cases),
        "tool_marker_present": sum(case["tool_marker_present"] for case in cases),
        "tool_marker_before_think_end": sum(
            case["tool_marker_before_think_end"] for case in cases
        ),
        "tool_marker_after_think_end": sum(case["tool_marker_after_think_end"] for case in cases),
        "tool_interrupt_without_think_end": sum(
            case["tool_interrupt_without_think_end"] for case in cases
        ),
        "recovered_reasoning_fallback_used": sum(
            case["recovered_reasoning_fallback_used"] for case in cases
        ),
    }
    checks = {
        "exactly_50_complete_native_streams": len(cases) == EXPECTED_CALLS,
        "case_identity_order_unique": len(by_key) == EXPECTED_CALLS,
        "duplicate_canary_request_bindings": all(canaries.values()),
    }
    passed = all(checks.values())
    return {
        "passed": passed,
        "decision": (
            "EVIDENCE_INTEGRITY_PASS_OFFICIAL_800_MAY_PROCEED"
            if passed
            else "EVIDENCE_INTEGRITY_FAIL_DO_NOT_PROCEED"
        ),
        "checks": checks,
        "canaries": canaries,
        "quality_observation_counts": quality_counts,
        "quality_observations_do_not_alone_invalidate_integrity": True,
    }


@contextlib.contextmanager
def live_lock() -> Iterable[None]:
    descriptor = os.open(ROOT / "runner.lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise GateError("another live runner holds runner.lock") from error
        os.ftruncate(descriptor, 0)
        os.write(descriptor, canonical_json_bytes({"pid": os.getpid(), "at": utc_now()}))
        os.fsync(descriptor)
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def _make_read_only(root: Path) -> None:
    paths = sorted(root.rglob("*"), key=lambda item: len(item.parts), reverse=True)
    for path in paths:
        if path.is_symlink():
            raise GateError(f"evidence contains symlink: {path}")
        os.chmod(path, 0o555 if path.is_dir() else 0o444)
    os.chmod(root, 0o555)


def _seal_evidence(
    run_dir: Path,
    outcome: dict[str, Any],
    *,
    success: bool,
    anchor_name: str,
) -> dict[str, Any]:
    result_name = "RESULT.json" if success else "FAILURE.json"
    seal_name = "_COMPLETE.json" if success else "_FAILED.json"
    atomic_json(run_dir / result_name, outcome)
    excluded = {"SHA256SUMS", "_COMPLETE.json", "_FAILED.json"}
    files = sorted(
        path for path in run_dir.rglob("*") if path.is_file() and path.name not in excluded
    )
    entries = {path.relative_to(run_dir).as_posix(): sha_file(path) for path in files}
    atomic_write(run_dir / "SHA256SUMS", expected_manifest(entries))
    seal = {
        "schema": "bf16-reference-native-streaming-live-seal-v4",
        "status": "complete" if success else "failed-sealed",
        "runner_sha256": outcome["runner_sha256"],
        "generate_calls_started": outcome["generate_calls_started"],
        "generate_calls_completed": outcome["generate_calls_completed"],
        "manifest_sha256": sha_file(run_dir / "SHA256SUMS"),
        "manifested_file_count": len(entries),
        "success": success,
    }
    atomic_json(run_dir / seal_name, seal)
    _make_read_only(run_dir)
    anchor_path = ROOT / anchor_name
    anchor = {
        "schema": "bf16-reference-native-streaming-external-anchor-v4",
        "created_at_utc": utc_now(),
        "run_relative_path": run_dir.relative_to(ROOT).as_posix(),
        "outcome": seal["status"],
        "runner_sha256": seal["runner_sha256"],
        "manifest_sha256": seal["manifest_sha256"],
        "seal_file": seal_name,
        "seal_sha256": sha_file(run_dir / seal_name),
        "local_guarantee": "tamper-evident-only",
        "immutability_instruction": (
            "Copy this anchor SHA256 to an independent append-only or remote system."
        ),
    }
    data = canonical_json_bytes(anchor)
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
    seal["external_anchor_sha256"] = sha_file(anchor_path)
    return seal


def _run_case(
    client: EndpointClient,
    case_dir: Path,
    item: dict[str, Any],
    row: dict[str, Any],
    tokenizer: Any,
    max_new_tokens: int,
    *,
    request_profile: str = "gate",
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    ensure_dir(case_dir)
    prompt = row["prompt"]
    rendered, prompt_ids = local_prompt_ids(tokenizer, prompt)
    if request_profile == "gate":
        payload = native_payload(prompt_ids, max_new_tokens)
    elif request_profile == "schema-canary":
        if max_new_tokens != CANARY_MAX_NEW_TOKENS:
            raise GateError("schema-canary max_new_tokens contract mismatch")
        payload = native_canary_payload(prompt_ids)
    else:
        raise GateError(f"unknown request profile: {request_profile!r}")
    request_body = canonical_json_bytes(payload)
    request_sha = sha_bytes(request_body)
    prompt_ids_sha = sha_bytes(canonical_json_bytes(prompt_ids))
    atomic_write(case_dir / "request.body", request_body)
    record = {
        "schema": SCHEMA,
        "status": "started",
        "started_at_utc": utc_now(),
        "case": item,
        "request_sha256": request_sha,
        "request": payload,
        "rendered_prompt_sha256": sha_bytes(rendered.encode()),
        "prompt_token_ids_sha256": prompt_ids_sha,
        "calls_started_before": client.calls_started,
    }
    atomic_json(case_dir / "CASE.json", record)
    raw_path = case_dir / "response.sse"
    transport = client.stream(payload, raw_path)
    raw = raw_path.read_bytes()
    if transport["status"] != 200:
        raise GateError(f"{item['key']}: HTTP status {transport['status']}")
    content_type = transport["headers"].get("content-type", "")
    if not content_type.lower().startswith("text/event-stream"):
        raise GateError(f"{item['key']}: unexpected content-type {content_type!r}")
    analysis = analyze_stream(raw, prompt_ids, tokenizer)
    output_ids = analysis.pop("output_token_ids")
    effective_ids = analysis["stop_trim"].pop("effective_ids")
    reasoning_ids = analysis["token_channels"].pop("reasoning_token_ids")
    public_content_ids = analysis["token_channels"].pop("public_content_token_ids")
    post_think_ids = analysis["token_channels"].pop("post_think_content_token_ids")
    atomic_json(case_dir / "output_token_ids.json", output_ids)
    atomic_json(case_dir / "effective_output_token_ids.json", effective_ids)
    atomic_json(case_dir / "reasoning_token_ids.json", reasoning_ids)
    atomic_json(case_dir / "public_content_token_ids.json", public_content_ids)
    atomic_json(case_dir / "post_think_content_token_ids.json", post_think_ids)
    record.update(
        {
            "status": "complete",
            "completed_at_utc": utc_now(),
            "calls_started_after": client.calls_started,
            "transport": {
                "status": transport["status"],
                "headers": transport["headers"],
                "raw_sha256": sha_bytes(raw),
                "raw_length": len(raw),
            },
            "analysis": analysis,
        }
    )
    atomic_json(case_dir / "CASE.json", record)
    channels = analysis["token_channels"]
    flags = channels["quality_flags"]
    summary = {
        "ordinal": item["ordinal"],
        "key": item["key"],
        "role": item["role"],
        "n": item["n"],
        "index": item["index"],
        "request_sha256": request_sha,
        "prompt_token_ids_sha256": prompt_ids_sha,
        "response_sse_sha256": record["transport"]["raw_sha256"],
        "output_token_ids_sha256": analysis["output_token_ids_sha256"],
        "finish_type": analysis["finish_reason"]["type"],
        "transition": channels["transition"],
        **flags,
    }
    public = {
        "schema": "bf16-reference-native-streaming-openai-tool-none-content-judge-input-v4",
        "gate_case": item,
        "frozen_row": row,
        "response": channels["public_content"],
        "response_channel": "pinned_kimi_k2_nonstream_content_tool_choice_none",
        "compatibility_contract": {
            "separate_reasoning": True,
            "tool_choice": "none",
            "tools": None,
            "tool_call_parser_applied": False,
        },
        "model_behavior_flags": flags,
        "response_sse_sha256": record["transport"]["raw_sha256"],
        "output_token_ids_sha256": analysis["output_token_ids_sha256"],
    }
    recovered = {
        "schema": "bf16-reference-native-streaming-recovered-diagnostic-input-v4",
        "official_jfbench_input": False,
        "gate_case": item,
        "frozen_row": row,
        "response": channels["recovered_diagnostic_content"],
        "response_channel": (
            "reasoning_content_fallback_non_official"
            if flags["recovered_reasoning_fallback_used"]
            else "pinned_kimi_k2_nonstream_content_tool_choice_none"
        ),
        "public_content_response": channels["public_content"],
        "post_think_content_diagnostic": channels["post_think_content_diagnostic"],
        "public_reasoning_content": channels["public_reasoning_content"],
        "model_behavior_flags": flags,
        "response_sse_sha256": record["transport"]["raw_sha256"],
        "output_token_ids_sha256": analysis["output_token_ids_sha256"],
    }
    return summary, public, recovered


def validate_schema_canary_boundary(
    tokenizer: Any,
    effective_ids: list[int],
    analysis: dict[str, Any],
    public_response: str,
) -> dict[str, Any]:
    """Fail closed unless the live canary exercised the v3 failure boundary."""
    if not isinstance(analysis, dict):
        raise GateError("schema canary analysis is missing or invalid")
    if not effective_ids or not all(exact_int(value) and value >= 0 for value in effective_ids):
        raise GateError("schema canary effective output IDs are invalid")
    positions = [index for index, token in enumerate(effective_ids) if token == THINK_END_ID]
    if not positions:
        raise GateError("schema canary did not emit exact think_end token 163607")
    position = positions[0]
    if position == 0 or position == len(effective_ids) - 1:
        raise GateError("schema canary think_end did not have output tokens on both sides")
    channels = analysis.get("token_channels")
    finish = analysis.get("finish_reason")
    if (
        not isinstance(channels, dict)
        or not isinstance(finish, dict)
        or finish.get("type") != "stop"
        or not exact_int(finish.get("matched"))
    ):
        raise GateError("schema canary did not finish with a native stop")
    flags = channels.get("quality_flags")
    if (
        channels.get("transition") != "think_end"
        or channels.get("think_end_position") is None
        or channels.get("channel_text_authority")
        != "validated_native_final_server_text"
        or not isinstance(flags, dict)
        or flags.get("missing_think_end") is not False
        or flags.get("empty_public_content") is not False
        or not isinstance(public_response, str)
        or not public_response.strip()
        or public_response != channels.get("public_content")
    ):
        raise GateError("schema canary parser transition/public-final assertion failed")
    server_text = analysis.get("server_text")
    direct = server_presentation_decode(tokenizer, effective_ids)
    if (
        not isinstance(server_text, str)
        or server_text != direct
        or analysis.get("stop_trim", {}).get("effective_text") != direct
    ):
        raise GateError("schema canary server text is not the pinned deployed presentation")
    generic_spaced = tokenizer.decode(
        effective_ids,
        skip_special_tokens=False,
        spaces_between_special_tokens=True,
    )
    if generic_spaced == direct:
        raise GateError(
            "schema canary did not exercise the special-token presentation boundary"
        )
    return {
        "status": "pass-exact-think-end-boundary",
        "think_end_token_id": THINK_END_ID,
        "think_end_position_in_effective_output_ids": position,
        "think_end_occurrences": len(positions),
        "preceding_token_id": effective_ids[position - 1],
        "following_token_id": effective_ids[position + 1],
        "tokens_exist_on_both_sides": True,
        "finish_type": "stop",
        "server_text_sha256": sha_bytes(direct.encode()),
        "generic_spaced_text_sha256": sha_bytes(generic_spaced.encode()),
        "generic_special_token_spacing_differs": True,
        "public_final_nonempty": True,
        "public_final_sha256": sha_bytes(public_response.encode()),
        "public_final_character_count": len(public_response),
        "contains_requested_canary_ok": "CANARY_OK" in public_response,
    }


def run_gate(endpoint: str, model: str, timeout: float, expected_sha: str) -> dict[str, Any]:
    runner_sha = sha_file(Path(__file__).resolve())
    if expected_sha != runner_sha:
        raise GateError(f"reviewed runner SHA mismatch: actual {runner_sha}")
    offline = verify_offline_seal()
    canary_prerequisite = verify_live_seal(canary=True)
    require_positive_canary_prerequisite(canary_prerequisite)
    verify_bindings()
    tokenizer, _ = load_tokenizer()
    rows, tiers = read_rows()
    panel = build_panel(rows, tiers)
    run_dir = ROOT / "live-run"
    anchor_name = "LIVE_ANCHOR.json"
    if run_dir.exists() or (ROOT / anchor_name).exists():
        raise GateError("refusing to overwrite live gate evidence")
    ensure_dir(run_dir)
    client = EndpointClient(endpoint, timeout, EXPECTED_CALLS)
    completed = 0
    summaries: list[dict[str, Any]] = []
    public_rows: list[dict[str, Any]] = []
    recovered_rows: list[dict[str, Any]] = []
    try:
        for item in panel:
            row = tiers[item["n"]][item["index"]]
            case_dir = run_dir / f"{item['ordinal']:02d}-{item['key']}"
            summary, public, recovered = _run_case(
                client,
                case_dir,
                item,
                row,
                tokenizer,
                MAX_NEW_TOKENS,
            )
            completed += 1
            summaries.append(summary)
            public_rows.append(public)
            recovered_rows.append(recovered)
        if client.calls_started != EXPECTED_CALLS or completed != EXPECTED_CALLS:
            raise GateError(
                f"call count invariant failed: started={client.calls_started}, "
                f"completed={completed}"
            )
        integrity = evaluate_integrity(summaries)
        if not integrity["passed"]:
            raise GateError(f"completed evidence failed integrity: {integrity}")
        public_bytes = b"".join(canonical_json_bytes(row) for row in public_rows)
        recovered_bytes = b"".join(canonical_json_bytes(row) for row in recovered_rows)
        atomic_write(run_dir / "OPENAI_TOOL_NONE_CONTENT_JUDGE_INPUTS.jsonl", public_bytes)
        atomic_write(
            run_dir / "RECOVERED_CHANNEL_DIAGNOSTIC_INPUTS.jsonl",
            recovered_bytes,
        )
        result = {
            "schema": SCHEMA,
            "status": "complete-integrity-pass",
            "completed_at_utc": utc_now(),
            "runner_sha256": runner_sha,
            "panel_contract_sha256": offline["PANEL_CONTRACT.json"],
            "request_contract_sha256": offline["REQUEST_CONTRACT.json"],
            "schema_canary_prerequisite": canary_prerequisite,
            "endpoint_origin": client.origin,
            "model_evidence_label": model,
            "native_response_model_identity_available": False,
            "generate_calls_started": client.calls_started,
            "generate_calls_completed": completed,
            "serial_concurrency": 1,
            "retries": 0,
            "other_network_calls": 0,
            "judge_calls": 0,
            "openai_tool_none_content_input_count": len(public_rows),
            "openai_tool_none_content_inputs_sha256": sha_bytes(public_bytes),
            "recovered_diagnostic_input_count": len(recovered_rows),
            "recovered_diagnostic_inputs_sha256": sha_bytes(recovered_bytes),
            "cases": summaries,
            "integrity_gate": integrity,
        }
        seal = _seal_evidence(run_dir, result, success=True, anchor_name=anchor_name)
        return {"result": result, "seal": seal}
    except BaseException as error:
        failure = {
            "schema": SCHEMA,
            "status": "failed",
            "failed_at_utc": utc_now(),
            "runner_sha256": runner_sha,
            "endpoint_origin": client.origin,
            "model_evidence_label": model,
            "generate_calls_started": client.calls_started,
            "generate_calls_completed": completed,
            "retries": 0,
            "other_network_calls": 0,
            "judge_calls": 0,
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
        }
        with contextlib.suppress(Exception):
            _seal_evidence(run_dir, failure, success=False, anchor_name=anchor_name)
        raise


def run_schema_canary(
    endpoint: str, model: str, timeout: float, expected_sha: str
) -> dict[str, Any]:
    runner_sha = sha_file(Path(__file__).resolve())
    if expected_sha != runner_sha:
        raise GateError(f"reviewed runner SHA mismatch: actual {runner_sha}")
    offline = verify_offline_seal()
    verify_bindings()
    tokenizer, _ = load_tokenizer()
    item = {
        "ordinal": 1,
        "key": "deterministic-think-end-boundary",
        "role": "schema_canary_not_gate_evidence",
        "n": 0,
        "index": -1,
        "prompt_sha256": sha_bytes(CANARY_PROMPT.encode()),
    }
    row = {
        "data_id": "schema-canary-v4-not-jfbench",
        "prompt": CANARY_PROMPT,
        "constraints": [],
    }
    run_dir = ROOT / "schema-canary-live"
    anchor_name = "SCHEMA_CANARY_ANCHOR.json"
    if run_dir.exists() or (ROOT / anchor_name).exists():
        raise GateError("refusing to overwrite schema-canary evidence")
    ensure_dir(run_dir)
    client = EndpointClient(endpoint, timeout, 1)
    completed = 0
    try:
        summary, public, recovered = _run_case(
            client,
            run_dir / f"01-{item['key']}",
            item,
            row,
            tokenizer,
            CANARY_MAX_NEW_TOKENS,
            request_profile="schema-canary",
        )
        completed = 1
        case_dir = run_dir / f"01-{item['key']}"
        effective_ids = read_json(case_dir / "effective_output_token_ids.json")
        case_record = read_json(case_dir / "CASE.json")
        boundary_assertion = validate_schema_canary_boundary(
            tokenizer,
            effective_ids,
            case_record["analysis"],
            public["response"],
        )
        result = {
            "schema": "bf16-reference-native-streaming-schema-canary-v4",
            "status": "complete-boundary-validated-schema-only-not-gate-evidence",
            "completed_at_utc": utc_now(),
            "runner_sha256": runner_sha,
            "request_contract_sha256": offline["REQUEST_CONTRACT.json"],
            "endpoint_origin": client.origin,
            "model_evidence_label": model,
            "generate_calls_started": client.calls_started,
            "generate_calls_completed": completed,
            "reused_as_gate_evidence": False,
            "prompt_sha256": sha_bytes(CANARY_PROMPT.encode()),
            "sampling": {
                "temperature": CANARY_TEMPERATURE,
                "top_p": CANARY_TOP_P,
                "max_new_tokens": CANARY_MAX_NEW_TOKENS,
            },
            "boundary_assertion": boundary_assertion,
            "summary": summary,
            "openai_tool_none_content_preview": public,
            "recovered_preview": recovered,
        }
        seal = _seal_evidence(run_dir, result, success=True, anchor_name=anchor_name)
        return {"result": result, "seal": seal}
    except BaseException as error:
        failure = {
            "schema": "bf16-reference-native-streaming-schema-canary-v4",
            "status": "failed",
            "failed_at_utc": utc_now(),
            "runner_sha256": runner_sha,
            "endpoint_origin": client.origin,
            "model_evidence_label": model,
            "generate_calls_started": client.calls_started,
            "generate_calls_completed": completed,
            "reused_as_gate_evidence": False,
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
        }
        with contextlib.suppress(Exception):
            _seal_evidence(run_dir, failure, success=False, anchor_name=anchor_name)
        raise


def _parse_manifest(path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        parts = line.split("  ", 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise GateError(f"invalid manifest line {line_number}")
        digest, name = parts
        try:
            int(digest, 16)
        except ValueError as error:
            raise GateError(f"non-hex manifest digest at line {line_number}") from error
        candidate = Path(name)
        if candidate.is_absolute() or ".." in candidate.parts or name in entries:
            raise GateError(f"unsafe/duplicate manifest path: {name}")
        entries[name] = digest
    if not entries:
        raise GateError("empty evidence manifest")
    return entries


def verify_live_seal(canary: bool = False) -> dict[str, Any]:
    verify_offline_seal()
    run_name = "schema-canary-live" if canary else "live-run"
    anchor_name = "SCHEMA_CANARY_ANCHOR.json" if canary else "LIVE_ANCHOR.json"
    run_dir = ROOT / run_name
    anchor_path = ROOT / anchor_name
    if (
        not run_dir.is_dir()
        or run_dir.is_symlink()
        or not anchor_path.is_file()
        or anchor_path.is_symlink()
    ):
        raise GateError("evidence run or anchor is missing/unsafe")
    seals = [name for name in ("_COMPLETE.json", "_FAILED.json") if (run_dir / name).is_file()]
    if len(seals) != 1:
        raise GateError(f"expected exactly one evidence seal, got {seals}")
    seal_path = run_dir / seals[0]
    seal = read_json(seal_path)
    anchor = read_json(anchor_path)
    manifest_path = run_dir / "SHA256SUMS"
    entries = _parse_manifest(manifest_path)
    excluded = {"SHA256SUMS", "_COMPLETE.json", "_FAILED.json"}
    actual = {
        path.relative_to(run_dir).as_posix()
        for path in run_dir.rglob("*")
        if path.is_file() and path.name not in excluded
    }
    symlinks = [path for path in run_dir.rglob("*") if path.is_symlink()]
    if symlinks or actual != set(entries):
        raise GateError("evidence file set or symlink invariant failed")
    for name, digest in entries.items():
        if sha_file(run_dir / name) != digest:
            raise GateError(f"evidence hash mismatch: {name}")
    if (
        seal.get("manifest_sha256") != sha_file(manifest_path)
        or seal.get("manifested_file_count") != len(entries)
        or seal.get("runner_sha256") != sha_file(Path(__file__).resolve())
        or anchor.get("run_relative_path") != run_name
        or anchor.get("manifest_sha256") != seal.get("manifest_sha256")
        or anchor.get("seal_file") != seal_path.name
        or anchor.get("seal_sha256") != sha_file(seal_path)
        or anchor.get("runner_sha256") != seal.get("runner_sha256")
        or anchor.get("outcome") != seal.get("status")
    ):
        raise GateError("seal/anchor semantic binding mismatch")
    for path in [run_dir, *run_dir.rglob("*")]:
        mode = 0o555 if path.is_dir() else 0o444
        if stat.S_IMODE(path.stat().st_mode) != mode:
            raise GateError(f"evidence mode mismatch: {path}")
    if stat.S_IMODE(anchor_path.stat().st_mode) != 0o444:
        raise GateError("anchor is not mode 0444")
    if seals[0] == "_COMPLETE.json":
        result = read_json(run_dir / "RESULT.json")
        expected = 1 if canary else EXPECTED_CALLS
        if (
            not seal.get("success")
            or result.get("generate_calls_started") != expected
            or result.get("generate_calls_completed") != expected
        ):
            raise GateError("successful evidence count semantics mismatch")
        if canary:
            tokenizer, _ = load_tokenizer()
            case_dir = run_dir / "01-deterministic-think-end-boundary"
            case_record = read_json(case_dir / "CASE.json")
            effective_ids = read_json(case_dir / "effective_output_token_ids.json")
            public = result.get("openai_tool_none_content_preview")
            if not isinstance(public, dict):
                raise GateError("successful canary public preview missing")
            boundary = validate_schema_canary_boundary(
                tokenizer,
                effective_ids,
                case_record.get("analysis"),
                public.get("response"),
            )
            if (
                result.get("status")
                != "complete-boundary-validated-schema-only-not-gate-evidence"
                or result.get("reused_as_gate_evidence") is not False
                or result.get("prompt_sha256") != sha_bytes(CANARY_PROMPT.encode())
                or result.get("sampling")
                != {
                    "temperature": CANARY_TEMPERATURE,
                    "top_p": CANARY_TOP_P,
                    "max_new_tokens": CANARY_MAX_NEW_TOKENS,
                }
                or result.get("boundary_assertion") != boundary
                or (run_dir / "OPENAI_TOOL_NONE_CONTENT_JUDGE_INPUTS.jsonl").exists()
                or (run_dir / "RECOVERED_CHANNEL_DIAGNOSTIC_INPUTS.jsonl").exists()
            ):
                raise GateError("successful schema-canary boundary semantics mismatch")
        else:
            public_path = run_dir / "OPENAI_TOOL_NONE_CONTENT_JUDGE_INPUTS.jsonl"
            recovered_path = run_dir / "RECOVERED_CHANNEL_DIAGNOSTIC_INPUTS.jsonl"
            if (
                not result.get("integrity_gate", {}).get("passed")
                or len(public_path.read_bytes().splitlines()) != EXPECTED_CALLS
                or len(recovered_path.read_bytes().splitlines()) != EXPECTED_CALLS
                or sha_file(public_path) != result.get("openai_tool_none_content_inputs_sha256")
                or sha_file(recovered_path) != result.get("recovered_diagnostic_inputs_sha256")
            ):
                raise GateError("successful gate export semantics mismatch")
    else:
        failure = read_json(run_dir / "FAILURE.json")
        if seal.get("success") or failure.get("status") != "failed":
            raise GateError("failed evidence semantics mismatch")
    return {
        "status": "verified-local-tamper-evidence",
        "run": run_name,
        "outcome": seal["status"],
        "manifest_sha256": sha_file(manifest_path),
        "seal_sha256": sha_file(seal_path),
        "external_anchor_sha256": sha_file(anchor_path),
        "file_count": len(entries),
        "network_calls": 0,
    }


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
    modes.add_argument("--verify-offline-seal", action="store_true")
    modes.add_argument("--schema-canary", action="store_true")
    modes.add_argument("--run", action="store_true")
    modes.add_argument("--verify-schema-canary-seal", action="store_true")
    modes.add_argument("--verify-live-seal", action="store_true")
    parser.add_argument("--endpoint", default=os.environ.get("BF16_REFERENCE_ENDPOINT"))
    parser.add_argument("--model", default=os.environ.get("BF16_REFERENCE_MODEL"))
    parser.add_argument("--timeout", type=float, default=7200.0)
    parser.add_argument("--expected-runner-sha256")
    args = parser.parse_args()
    live_mode = args.run or args.schema_canary
    try:
        if live_mode:
            if not args.endpoint or not args.model or not args.expected_runner_sha256:
                raise GateError(
                    "live mode requires endpoint, model evidence label, and expected runner SHA"
                )
            if args.timeout <= 0:
                raise GateError("timeout must be positive")
            with live_lock():
                if args.schema_canary:
                    result = run_schema_canary(
                        args.endpoint,
                        args.model,
                        args.timeout,
                        args.expected_runner_sha256,
                    )
                else:
                    result = run_gate(
                        args.endpoint,
                        args.model,
                        args.timeout,
                        args.expected_runner_sha256,
                    )
        else:
            if args.endpoint or args.model or args.expected_runner_sha256:
                raise GateError(
                    "offline modes reject endpoint/model/live SHA arguments and environment variables"
                )
            with sockets_forbidden():
                if args.preflight:
                    result = offline_preflight()
                elif args.self_test:
                    verify_bindings()
                    tokenizer, _ = load_tokenizer()
                    result = run_self_tests(tokenizer)
                elif args.seal_offline:
                    result = seal_offline()
                elif args.verify_offline_seal:
                    result = verify_offline_seal()
                elif args.verify_schema_canary_seal:
                    result = verify_live_seal(canary=True)
                else:
                    result = verify_live_seal(canary=False)
        print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
        return 0
    except BaseException as error:
        if isinstance(error, KeyboardInterrupt):
            print("ERROR: KeyboardInterrupt", file=sys.stderr)
            return 130
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
