#!/usr/bin/env python3
"""Fail-closed BF16 Kimi reasoning-boundary diagnostic, recovery attempt 2.

Live execution is impossible without an explicit ``--endpoint``.  ``--preflight``
and ``--self-test`` are offline: they verify the frozen panel/provenance and the
evidence parser respectively without opening a socket.

Stage policy:
* stage 1 uses seed 42;
* stage 2 uses seed 424242 and requires a sealed stage-1 result;
* auto runs stage 2 only when stage 1 is clean, both controls pass, and fewer
  than three of the six historical anomalies reproduce as
  ``model_omitted_transition`` or ``parser_fault``.

The reviewed recovery never calls ``/v1/tokenize``.  It uses a hash-pinned copy
of the exact BF16 tokenizer and chat-template assets to construct ``input_ids``.
Before generation, marker IDs must round-trip through the live detokenizer.  For
each case, live detokenization must agree with local detokenization, and the
non-streaming token shadow must echo the locally constructed prompt IDs exactly.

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
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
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


SCHEMA = "bf16-parser-boundary-diagnostic-v3-local-tokenizer"
MODEL = "SakanaAI/Namazu-BF16"
SGLANG_COMMIT = "d01bd99bf2d8aadb1b7f8c76ed6ca534337cb6c3"
FROZEN = Path(
    "/home/ec2-user/code/namazu_quality/jfbench/data/jfbench_frozen_v3_seed42/test.jsonl.zst"
)
FROZEN_SHA256 = "fa28dca73559e5920774c51b448cb2313456e35890a43e4b243c869ce877967b"
RECOVERY_ROOT = Path(__file__).resolve().parent
RECOVERY_PARENT = RECOVERY_ROOT.parent
LOCAL_TOKENIZER_ROOT = RECOVERY_ROOT / "assets"
LOCAL_TOKENIZATION_PATH = RECOVERY_ROOT / "LOCAL_TOKENIZATION.json"
LOCAL_TOKENIZATION_MANIFEST = RECOVERY_ROOT / "LOCAL_TOKENIZATION.SHA256SUM"
LOCAL_TOKENIZATION_SEAL = RECOVERY_ROOT / "_LOCAL_TOKENIZATION_COMPLETE.json"
ATTEMPT_1_SNAPSHOT = RECOVERY_PARENT / "attempt-1-failed"
ATTEMPT_1_MANIFEST_SHA256 = (
    "a0b90a6afa31d20f9479159f655a89dbe9f2bb7e64afb848523c71c9217e7bfc"
)
ATTEMPT_1_SEAL_SHA256 = (
    "844a45367c6e257ec5682528dd2bd5cd89cebeebff803a85bf0e3260e55c6f8d"
)
ATTEMPT_1_FILES = {
    "run_bf16_parser_diag.py": (
        "47080832c577da079bdac3c21cf377c56f62d4340be725f8e87b0f4a533c7130"
    ),
    "runner.lock": "3a019843124461c535d267d79e0ccc7643023c5e1318761fa330796bec778de5",
    "stage-1/FAILURE.json": (
        "84bb2d401e9cb68fc27b64cb64d0f0deb43a638bcea96a2214410539e6d869af"
    ),
    "stage-1/PREFLIGHT.json": (
        "b431b643ae7276f69a3a4f25d59c90049cf8ce3ddc5cd54cc1a628eba528fb37"
    ),
    "stage-1/READINESS.json": (
        "582d0518f414a4add4379c39f862bb0fc1bd29b03d8e35e107d772765baf614e"
    ),
}
LOCAL_ASSET_MANIFEST_SHA256 = (
    "d3044a0e10b0794ad0a500c5c100232ff95a6d53441819963e7d38a344c2a1e9"
)
LOCAL_ASSET_SHA256 = {
    "chat_template.jinja": (
        "c0e89eeb4886b9538b4f96d3e27e773c80d723bf4e4a6378d402cc6c905fa402"
    ),
    "tiktoken.model": "b6c497a7469b33ced9c38afb1ad6e47f03f5e5dc05f15930799210ec050c5103",
    "tokenization_kimi.py": (
        "2ab1ffb6f5c4380758bd8d9752ff1041c09024182676a4311528fbdf92fb9599"
    ),
    "tokenizer_config.json": (
        "3568e0050b222606e3986bee096f73b8513f5d33632d686c20b88bf1c64219d8"
    ),
    "tool_declaration_ts.py": (
        "97e09ed262f1cd38f87584eaa46c5d4d5b3c9725dd299b21642f389040794ebc"
    ),
}
LOCAL_DEPENDENCY_VERSIONS = {
    "jinja2": "3.1.6",
    "tiktoken": "0.12.0",
    "tokenizers": "0.22.1",
    "transformers": "4.57.1",
}
LOCAL_TOKENIZER_CLASS = "assets.tokenization_kimi.TikTokenTokenizer"
LOCAL_MODEL_MAX_LENGTH = 1000000000000000019884624838656
EXPECTED_MARKER_IDS = {
    "think_start": [163606],
    "think_end": [163607],
    "tool_start": [163595],
}
PANEL_RECORDS_SHA256 = "305866a87963f2aee0f8ec66869f9fba90cc4abcbdbe0ec0f6b7f23b871de9a0"
PANEL_TOKENIZATION_GOLDENS = {
    "n2-index041": (
        "84ad2f2699a48dd1b1b591e804b38b027700a52486dae3daba24534f7764c3c7",
        149,
        "97fd1d3da21dfda39fd0ed4d179f128d1becff732da2edda2b9a248ace0c360b",
    ),
    "n2-index065": (
        "04e277bd88889783290b5638df115bc6f945d0c4bcd751aec54cea89bc752a3b",
        297,
        "da8ca2cb769a6561667e658c4a19af6b9eca8313737ea328ef9515ebcd94dcbb",
    ),
    "n4-index054": (
        "22e523cfc1cc86b1b7745350875d13a90e52f1b5d86ad12c39c3bfcd76993633",
        397,
        "c8a0d4c27729c32c8802f23831a9b956936b0e46ed172590cdc11978e4e7d1f5",
    ),
    "n4-index197": (
        "b28396b90274c9f5ed3360054b33e27856b1af8c9c98c04adeead9a356ab2055",
        209,
        "8feb66c5aa4b59a0644a52c9ea49cfc5724da457c94b1ba9759812313fd6ce8c",
    ),
    "n8-index134": (
        "e5e734228824b5321d4b3f8af4d595bafc22cfa3c1f33819762a5c359da69550",
        433,
        "36bf54703269fdcdfd606dfcf38808601938bd3ba669c8d80e027a2754ddcb8e",
    ),
    "n8-index173": (
        "4b7ba598b650f47fbff451072ed0caf4bcffc24d5db0b2d9ea3c61a0f72fbfd3",
        353,
        "fed8b134be28483366aa1333f563653185419cb440bd42e91c3d6586bac08507",
    ),
    "n2-index120": (
        "8abce85878c8b0d04fff199ae91841c5cbe0e8955e536a64e0bc2f0fb26660eb",
        327,
        "b1509485dc90ee45821426db631e6c3e0d6c3e0b2cfdc4c7632d0b0d4f7d1392",
    ),
    "n8-index137": (
        "122cccaf91cfe62b78bb86bac480ebaef0dde67ecac71a6c83f6fb80d4addc97",
        440,
        "8e696d8cc767553e5475e6c09b61dedaab18898b65765c743875d1cb3c15323d",
    ),
}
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


def expected_manifest_bytes(entries: dict[str, str]) -> bytes:
    return "".join(f"{digest}  {name}\n" for name, digest in entries.items()).encode()


def verify_attempt_1_snapshot() -> dict[str, Any]:
    original_hashes = {}
    snapshot_hashes = {}
    for relative, expected in ATTEMPT_1_FILES.items():
        original = RECOVERY_PARENT / relative
        snapshot = ATTEMPT_1_SNAPSHOT / relative
        if not original.is_file() or not snapshot.is_file():
            raise DiagnosticError(f"attempt-1 evidence is missing: {relative}")
        original_digest = sha_file(original)
        snapshot_digest = sha_file(snapshot)
        if original_digest != expected:
            raise DiagnosticError(f"attempt-1 original changed: {relative}")
        if snapshot_digest != expected:
            raise DiagnosticError(f"attempt-1 snapshot changed: {relative}")
        original_hashes[relative] = original_digest
        snapshot_hashes[relative] = snapshot_digest
    manifest = ATTEMPT_1_SNAPSHOT / "SHA256SUMS"
    seal = ATTEMPT_1_SNAPSHOT / "_FAILED"
    if sha_file(manifest) != ATTEMPT_1_MANIFEST_SHA256:
        raise DiagnosticError("attempt-1 snapshot manifest changed")
    if manifest.read_bytes() != expected_manifest_bytes(ATTEMPT_1_FILES):
        raise DiagnosticError("attempt-1 snapshot manifest content mismatch")
    if sha_file(seal) != ATTEMPT_1_SEAL_SHA256:
        raise DiagnosticError("attempt-1 snapshot seal changed")
    seal_obj = read_json(seal)
    if (
        seal_obj.get("status") != "preserved_failed_before_generation"
        or seal_obj.get("manifest_sha256") != ATTEMPT_1_MANIFEST_SHA256
        or seal_obj.get("manifested_file_count") != len(ATTEMPT_1_FILES)
        or seal_obj.get("generation_requests_started") != 0
        or seal_obj.get("original_http_response_body_preserved") is not False
        or seal_obj.get("manual_reproductions_are_separate_evidence") is not True
    ):
        raise DiagnosticError("attempt-1 snapshot seal semantics mismatch")
    return {
        "snapshot_root": str(ATTEMPT_1_SNAPSHOT),
        "manifest_sha256": ATTEMPT_1_MANIFEST_SHA256,
        "seal_sha256": ATTEMPT_1_SEAL_SHA256,
        "original_hashes": original_hashes,
        "snapshot_hashes": snapshot_hashes,
        "generation_requests_started": 0,
    }


def verify_local_assets() -> dict[str, Any]:
    if not LOCAL_TOKENIZER_ROOT.is_dir():
        raise DiagnosticError("local tokenizer asset directory is missing")
    symlinks = [
        path.relative_to(LOCAL_TOKENIZER_ROOT).as_posix()
        for path in LOCAL_TOKENIZER_ROOT.rglob("*")
        if path.is_symlink()
    ]
    if LOCAL_TOKENIZER_ROOT.is_symlink() or symlinks:
        raise DiagnosticError(f"local tokenizer assets contain symlinks: {symlinks}")
    actual = {
        path.relative_to(LOCAL_TOKENIZER_ROOT).as_posix()
        for path in LOCAL_TOKENIZER_ROOT.rglob("*")
        if path.is_file()
    }
    expected = set(LOCAL_ASSET_SHA256)
    if actual != expected:
        raise DiagnosticError(
            "local tokenizer asset file-set mismatch: "
            f"unexpected={sorted(actual - expected)}, missing={sorted(expected - actual)}"
        )
    hashes = {}
    for relative, expected_hash in LOCAL_ASSET_SHA256.items():
        digest = sha_file(LOCAL_TOKENIZER_ROOT / relative)
        if digest != expected_hash:
            raise DiagnosticError(f"local tokenizer asset changed: {relative}")
        hashes[relative] = digest
    manifest = RECOVERY_ROOT / "ASSET_SHA256SUMS"
    if sha_file(manifest) != LOCAL_ASSET_MANIFEST_SHA256:
        raise DiagnosticError("local tokenizer asset manifest changed")
    manifest_entries = {f"assets/{name}": digest for name, digest in LOCAL_ASSET_SHA256.items()}
    if manifest.read_bytes() != expected_manifest_bytes(manifest_entries):
        raise DiagnosticError("local tokenizer asset manifest content mismatch")
    return {
        "root": str(LOCAL_TOKENIZER_ROOT),
        "manifest_sha256": LOCAL_ASSET_MANIFEST_SHA256,
        "file_count": len(hashes),
        "files": hashes,
    }


def load_local_tokenizer() -> tuple[Any, dict[str, Any]]:
    asset_evidence = verify_local_assets()
    versions = {
        name: importlib.metadata.version(name) for name in LOCAL_DEPENDENCY_VERSIONS
    }
    if versions != LOCAL_DEPENDENCY_VERSIONS:
        raise DiagnosticError(
            f"local tokenizer dependency drift: expected={LOCAL_DEPENDENCY_VERSIONS}, "
            f"actual={versions}"
        )
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.dont_write_bytecode = True
    root_string = str(RECOVERY_ROOT)
    if root_string not in sys.path:
        sys.path.insert(0, root_string)
    from assets.tokenization_kimi import TikTokenTokenizer

    tokenizer = TikTokenTokenizer.from_pretrained(
        LOCAL_TOKENIZER_ROOT,
        local_files_only=True,
    )
    class_name = f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}"
    if class_name != LOCAL_TOKENIZER_CLASS:
        raise DiagnosticError(f"unexpected local tokenizer class: {class_name}")
    if tokenizer.model_max_length != LOCAL_MODEL_MAX_LENGTH:
        raise DiagnosticError("local tokenizer model_max_length changed")
    marker_ids = {}
    marker_decodes = {}
    for name, marker in MARKERS.items():
        ids = tokenizer.encode(marker, add_special_tokens=False)
        if ids != EXPECTED_MARKER_IDS[name]:
            raise DiagnosticError(f"local marker ID mismatch for {name}: {ids}")
        decoded = {
            str(skip).lower(): tokenizer.decode(ids, skip_special_tokens=skip)
            for skip in (False, True)
        }
        if decoded != {"false": marker, "true": marker}:
            raise DiagnosticError(f"local marker decode mismatch for {name}: {decoded}")
        marker_ids[name] = ids
        marker_decodes[name] = decoded
    fixture_rendered, fixture_ids = local_prompt_ids(tokenizer, "Hello")
    if sha_bytes(fixture_rendered.encode()) != (
        "51384a5e08dfa02c08c2188c5536807241da556949b125b285daf843b85afc0f"
    ):
        raise DiagnosticError("local tokenizer rendered-prompt fixture changed")
    if sha_bytes(canonical_json_bytes(fixture_ids)) != (
        "b69f0bddefe99eb5f4de3297532c13d2db00c58433b6359c0a4eef5c3a73e8d5"
    ):
        raise DiagnosticError("local tokenizer prompt-ID fixture changed")
    fixture_decoded = tokenizer.decode(fixture_ids)
    if sha_bytes(fixture_decoded.encode()) != (
        "51384a5e08dfa02c08c2188c5536807241da556949b125b285daf843b85afc0f"
    ):
        raise DiagnosticError("local tokenizer decoded-prompt fixture changed")
    return tokenizer, {
        "class": class_name,
        "model_max_length_decimal": str(tokenizer.model_max_length),
        "dependency_versions": versions,
        "assets": asset_evidence,
        "marker_ids": marker_ids,
        "marker_decodes": marker_decodes,
        "fixture": {
            "rendered_sha256": sha_bytes(fixture_rendered.encode()),
            "prompt_ids_sha256": sha_bytes(canonical_json_bytes(fixture_ids)),
            "decoded_sha256": sha_bytes(fixture_decoded.encode()),
            "prompt_token_count": len(fixture_ids),
        },
        "offline_only": True,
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
    if not isinstance(rendered, str) or not rendered:
        raise DiagnosticError("local tokenizer produced an empty/non-string rendered prompt")
    expected_rendered = (
        "<|im_user|>user<|im_middle|>"
        + prompt
        + "<|im_end|><|im_assistant|>assistant<|im_middle|><think>"
    )
    if rendered != expected_rendered:
        raise DiagnosticError("local chat template did not produce the exact frozen rendering")
    prompt_ids = tokenizer.encode(rendered)
    if (
        not isinstance(prompt_ids, list)
        or not prompt_ids
        or not all(type(value) is int for value in prompt_ids)
    ):
        raise DiagnosticError("local tokenizer did not produce a nonempty integer ID list")
    direct_ids = tokenizer.model.encode(rendered, allowed_special="all")
    if prompt_ids != direct_ids:
        raise DiagnosticError("wrapper and direct Tiktoken prompt IDs disagree")
    if tokenizer.decode(prompt_ids) != rendered:
        raise DiagnosticError("local prompt IDs do not decode exactly to the rendered prompt")
    return rendered, prompt_ids


def historical_paths(case: PanelCase) -> tuple[Path, Path]:
    tier = HISTORICAL_RECOVERY / f"tier-{case.n}"
    return (
        tier / f"index-{case.index:03d}-selected.json",
        tier / f"index-{case.index:03d}-attempt-1.json",
    )


def offline_preflight() -> dict[str, Any]:
    attempt_1 = verify_attempt_1_snapshot()
    tokenizer, tokenizer_evidence = load_local_tokenizer()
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
    panel_records = []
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
        rendered_prompt, local_ids = local_prompt_ids(tokenizer, prompt)
        tokenization_record = {
            "key": case.key,
            "prompt_sha256": sha_bytes(prompt.encode()),
            "render_sha256": sha_bytes(rendered_prompt.encode()),
            "prompt_ids_count": len(local_ids),
            "prompt_ids_sha256": sha_bytes(canonical_json_bytes(local_ids)),
            "first_ids": local_ids[:8],
            "last_ids": local_ids[-8:],
        }
        expected_render, expected_count, expected_ids = PANEL_TOKENIZATION_GOLDENS[case.key]
        if (
            tokenization_record["render_sha256"] != expected_render
            or tokenization_record["prompt_ids_count"] != expected_count
            or tokenization_record["prompt_ids_sha256"] != expected_ids
        ):
            raise DiagnosticError(f"{case.key}: local tokenization disagrees with golden")
        panel_records.append(tokenization_record)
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
                "local_tokenization": {
                    "rendered_prompt": rendered_prompt,
                    "prompt_token_ids": local_ids,
                    "golden_record": tokenization_record,
                    "wrapper_equals_direct_tiktoken": True,
                    "local_decode_equals_rendered": True,
                },
                "frozen_row": row,
            }
        )
    panel_records_digest = sha_bytes(canonical_json_bytes(panel_records))
    if panel_records_digest != PANEL_RECORDS_SHA256:
        raise DiagnosticError(
            f"canonical panel-tokenization digest mismatch: {panel_records_digest}"
        )
    return {
        "schema": SCHEMA,
        "checked_at_utc": utc_now(),
        "frozen_path": str(FROZEN),
        "frozen_sha256": FROZEN_SHA256,
        "historical_serve_sha256": HISTORICAL_SERVE_SHA256,
        "diagnostic_serve_sha256": DIAGNOSTIC_SERVE_SHA256,
        "runner_sha256": sha_file(Path(__file__).resolve()),
        "recovery_attempt": 2,
        "attempt_1_preservation": attempt_1,
        "local_tokenizer": tokenizer_evidence,
        "panel_tokenization_records": panel_records,
        "panel_tokenization_records_sha256": panel_records_digest,
        "live_tokenize_endpoint_calls": 0,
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
                "messages are required; hash-pinned local input_ids bypass live chat-template "
                "tokenization while messages remain available for stop/tool metadata; prompt "
                "IDs/meta info are non-streaming-only response extensions"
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


def local_tokenization_payload(preflight: dict[str, Any]) -> dict[str, Any]:
    panel = []
    for item in preflight["panel"]:
        local = item["local_tokenization"]
        panel.append(
            {
                "key": item["key"],
                "prompt_sha256": item["prompt_sha256"],
                "rendered_prompt_sha256": local["golden_record"]["render_sha256"],
                "prompt_token_ids": local["prompt_token_ids"],
                "prompt_token_ids_sha256": local["golden_record"]["prompt_ids_sha256"],
                "prompt_token_count": local["golden_record"]["prompt_ids_count"],
                "first_ids": local["golden_record"]["first_ids"],
                "last_ids": local["golden_record"]["last_ids"],
                "wrapper_equals_direct_tiktoken": local[
                    "wrapper_equals_direct_tiktoken"
                ],
                "local_decode_equals_rendered": local["local_decode_equals_rendered"],
            }
        )
    return {
        "schema": "bf16-parser-local-tokenization-v1",
        "status": "complete-offline-before-network",
        "created_at_utc": utc_now(),
        "runner_sha256": preflight["runner_sha256"],
        "frozen_sha256": preflight["frozen_sha256"],
        "attempt_1_manifest_sha256": preflight["attempt_1_preservation"][
            "manifest_sha256"
        ],
        "attempt_1_seal_sha256": preflight["attempt_1_preservation"]["seal_sha256"],
        "local_tokenizer": preflight["local_tokenizer"],
        "marker_ids": preflight["local_tokenizer"]["marker_ids"],
        "panel_tokenization_records": preflight["panel_tokenization_records"],
        "panel_tokenization_records_sha256": preflight[
            "panel_tokenization_records_sha256"
        ],
        "panel": panel,
        "live_tokenize_endpoint_calls": 0,
        "network_calls": 0,
    }


def seal_local_tokenization(preflight: dict[str, Any]) -> dict[str, Any]:
    paths = (
        LOCAL_TOKENIZATION_PATH,
        LOCAL_TOKENIZATION_MANIFEST,
        LOCAL_TOKENIZATION_SEAL,
    )
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise DiagnosticError(f"refusing to overwrite local-tokenization seal: {existing}")
    payload = local_tokenization_payload(preflight)
    atomic_json(LOCAL_TOKENIZATION_PATH, payload)
    payload_sha256 = sha_file(LOCAL_TOKENIZATION_PATH)
    manifest_bytes = (
        f"{payload_sha256}  {LOCAL_TOKENIZATION_PATH.name}\n".encode()
    )
    atomic_write(LOCAL_TOKENIZATION_MANIFEST, manifest_bytes)
    seal = {
        "schema": "bf16-parser-local-tokenization-seal-v1",
        "status": "complete-offline-before-network",
        "sealed_at_utc": utc_now(),
        "runner_sha256": preflight["runner_sha256"],
        "payload_sha256": payload_sha256,
        "manifest_sha256": sha_file(LOCAL_TOKENIZATION_MANIFEST),
        "panel_tokenization_records_sha256": PANEL_RECORDS_SHA256,
        "network_calls": 0,
    }
    atomic_json(LOCAL_TOKENIZATION_SEAL, seal)
    return verify_sealed_local_tokenization(preflight)


def verify_sealed_local_tokenization(preflight: dict[str, Any]) -> dict[str, Any]:
    for path in (
        LOCAL_TOKENIZATION_PATH,
        LOCAL_TOKENIZATION_MANIFEST,
        LOCAL_TOKENIZATION_SEAL,
    ):
        if not path.is_file() or path.is_symlink():
            raise DiagnosticError(f"local-tokenization seal file missing/unsafe: {path.name}")
    payload_sha256 = sha_file(LOCAL_TOKENIZATION_PATH)
    expected_manifest = f"{payload_sha256}  {LOCAL_TOKENIZATION_PATH.name}\n".encode()
    if LOCAL_TOKENIZATION_MANIFEST.read_bytes() != expected_manifest:
        raise DiagnosticError("local-tokenization manifest mismatch")
    payload = read_json(LOCAL_TOKENIZATION_PATH)
    seal = read_json(LOCAL_TOKENIZATION_SEAL)
    expected = local_tokenization_payload(preflight)
    expected["created_at_utc"] = payload.get("created_at_utc")
    if payload != expected:
        raise DiagnosticError("sealed local-tokenization payload disagrees with preflight")
    if (
        seal.get("schema") != "bf16-parser-local-tokenization-seal-v1"
        or seal.get("status") != "complete-offline-before-network"
        or seal.get("runner_sha256") != preflight["runner_sha256"]
        or seal.get("payload_sha256") != payload_sha256
        or seal.get("manifest_sha256") != sha_file(LOCAL_TOKENIZATION_MANIFEST)
        or seal.get("panel_tokenization_records_sha256") != PANEL_RECORDS_SHA256
        or seal.get("network_calls") != 0
    ):
        raise DiagnosticError("local-tokenization completion seal mismatch")
    return {
        "payload_path": str(LOCAL_TOKENIZATION_PATH),
        "payload_sha256": payload_sha256,
        "manifest_path": str(LOCAL_TOKENIZATION_MANIFEST),
        "manifest_sha256": sha_file(LOCAL_TOKENIZATION_MANIFEST),
        "seal_path": str(LOCAL_TOKENIZATION_SEAL),
        "seal_sha256": sha_file(LOCAL_TOKENIZATION_SEAL),
        "panel_tokenization_records_sha256": PANEL_RECORDS_SHA256,
        "network_calls": 0,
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
    tokenizer: Any,
    marker_ids: dict[str, list[int]],
    expected_local_tokenization: dict[str, Any],
    pre_generation_gate: dict[str, Any],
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
        rendered_prompt, prompt_ids = local_prompt_ids(tokenizer, prompt)
        if (
            rendered_prompt != expected_local_tokenization["rendered_prompt"]
            or prompt_ids != expected_local_tokenization["prompt_token_ids"]
        ):
            raise DiagnosticError(f"{case.key}: local prompt tokenization changed after preflight")
        if (
            pre_generation_gate.get("key") != case.key
            or pre_generation_gate.get("prompt_token_ids_sha256")
            != sha_bytes(canonical_json_bytes(prompt_ids))
            or pre_generation_gate.get("live_text_equals_rendered") is not True
        ):
            raise DiagnosticError(f"{case.key}: sealed pre-generation gate mismatch")
        atomic_json(
            case_dir / "local-tokenization.json",
            {
                "source": "hash-pinned-local-bf16-tokenizer",
                "live_tokenize_endpoint_called": False,
                "local_tokenizer_class": LOCAL_TOKENIZER_CLASS,
                "asset_manifest_sha256": LOCAL_ASSET_MANIFEST_SHA256,
                "messages": [{"role": "user", "content": prompt}],
                "chat_template_kwargs": {"thinking": True},
                "tool_choice": "none",
                "rendered_prompt": rendered_prompt,
                "prompt_token_ids": prompt_ids,
                "golden_record": expected_local_tokenization["golden_record"],
                "wrapper_equals_direct_tiktoken": True,
                "local_decode_equals_rendered": True,
                "pre_generation_gate": pre_generation_gate,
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
            raise DiagnosticError(
                f"{case.key}: shadow prompt IDs differ from hash-pinned local input_ids"
            )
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
                "prompt_token_ids_sha256": sha_bytes(canonical_json_bytes(prompt_ids)),
                "shadow_prompt_ids_match_local": True,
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


def probe_markers(
    client: EndpointClient,
    tokenizer: Any,
    progress_path: Path | None = None,
    progress_state: dict[str, Any] | None = None,
) -> tuple[dict[str, list[int]], dict[str, Any]]:
    ids_by_name = {}
    evidence = {}
    for name, marker in MARKERS.items():
        ids = tokenizer.encode(marker, add_special_tokens=False)
        if ids != EXPECTED_MARKER_IDS[name]:
            raise DiagnosticError(f"marker {name} local IDs changed: {ids}")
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
            expected_text = tokenizer.decode(ids, skip_special_tokens=skip)
            if detok.get("text") != expected_text:
                raise DiagnosticError(
                    f"marker {name} live/local detokenization mismatch for skip={skip}"
                )
            detokenizations[str(skip).lower()] = {
                "request": detok_payload,
                "response": detok,
                "transport": detok_transport,
                "local_text": expected_text,
                "matches_local_exactly": True,
            }
        if detokenizations["false"]["response"].get("text") != marker:
            raise DiagnosticError(f"marker {name} failed exact round trip")
        ids_by_name[name] = ids
        evidence[name] = {
            "text": marker,
            "token_ids": ids,
            "token_id_source": "hash-pinned-local-bf16-tokenizer",
            "live_tokenize_endpoint_called": False,
            "local_tokenizer_class": LOCAL_TOKENIZER_CLASS,
            "asset_manifest_sha256": LOCAL_ASSET_MANIFEST_SHA256,
            "detokenizations": detokenizations,
        }
        if progress_path is not None:
            if progress_state is None:
                raise DiagnosticError("marker progress path requires shared progress state")
            progress_state["status"] = "marker-probes-in-progress"
            progress_state["marker_probes"] = dict(evidence)
            atomic_json(progress_path, progress_state)
    return ids_by_name, evidence


def run_pre_generation_gates(
    client: EndpointClient,
    stage_dir: Path,
    preflight: dict[str, Any],
    tokenizer: Any,
) -> tuple[dict[str, list[int]], dict[str, Any], dict[str, dict[str, Any]], dict[str, Any]]:
    evidence_path = stage_dir / "PRE_GENERATION_GATES.json"
    manifest_path = stage_dir / "PRE_GENERATION_GATES.SHA256SUM"
    complete_path = stage_dir / "_PRE_GENERATION_COMPLETE"
    failed_path = stage_dir / "_PRE_GENERATION_FAILED"
    state: dict[str, Any] = {
        "schema": SCHEMA,
        "status": "started",
        "started_at_utc": utc_now(),
        "generation_requests_started": 0,
        "live_tokenize_endpoint_calls": 0,
        "marker_probes": {},
        "prompt_gates": [],
    }
    atomic_json(evidence_path, state)
    try:
        marker_ids, marker_evidence = probe_markers(
            client, tokenizer, evidence_path, state
        )
        state["marker_probes"] = marker_evidence
        state["status"] = "prompt-detokenize-in-progress"
        atomic_json(evidence_path, state)
        prompt_gates = {}
        for item in preflight["panel"]:
            key = item["key"]
            prompt = item["frozen_row"]["prompt"]
            expected_local = item["local_tokenization"]
            rendered_prompt, prompt_ids = local_prompt_ids(tokenizer, prompt)
            if (
                rendered_prompt != expected_local["rendered_prompt"]
                or prompt_ids != expected_local["prompt_token_ids"]
            ):
                raise DiagnosticError(f"{key}: pre-generation local tokenization drift")
            payload = {
                "model": MODEL,
                "tokens": prompt_ids,
                "skip_special_tokens": False,
            }
            detokenized, transport = checked_json(
                client,
                "/v1/detokenize",
                payload,
                f"{key} pre-generation prompt detokenize",
            )
            if detokenized.get("text") != rendered_prompt:
                raise DiagnosticError(
                    f"{key}: live detokenization does not equal exact rendered prompt"
                )
            gate = {
                "key": key,
                "prompt_sha256": item["prompt_sha256"],
                "rendered_prompt_sha256": sha_bytes(rendered_prompt.encode()),
                "prompt_token_ids": prompt_ids,
                "prompt_token_ids_sha256": sha_bytes(canonical_json_bytes(prompt_ids)),
                "request": payload,
                "response": detokenized,
                "transport": transport,
                "live_text_equals_rendered": True,
            }
            prompt_gates[key] = gate
            state["prompt_gates"].append(gate)
            atomic_json(evidence_path, state)
        if list(prompt_gates) != [case.key for case in PANEL]:
            raise DiagnosticError("pre-generation prompt gate order/cardinality mismatch")
        state.update(
            {
                "status": "complete",
                "completed_at_utc": utc_now(),
                "all_marker_gates_passed": True,
                "all_prompt_gates_passed": True,
                "prompt_gate_count": len(prompt_gates),
            }
        )
        atomic_json(evidence_path, state)
        payload_sha256 = sha_file(evidence_path)
        atomic_write(
            manifest_path,
            f"{payload_sha256}  {evidence_path.name}\n".encode(),
        )
        complete = {
            "schema": SCHEMA,
            "status": "complete-before-generation",
            "sealed_at_utc": utc_now(),
            "evidence_sha256": payload_sha256,
            "manifest_sha256": sha_file(manifest_path),
            "marker_gate_count": len(marker_ids),
            "prompt_gate_count": len(prompt_gates),
            "generation_requests_started": 0,
            "live_tokenize_endpoint_calls": 0,
        }
        atomic_json(complete_path, complete)
        return marker_ids, marker_evidence, prompt_gates, {
            "evidence_sha256": payload_sha256,
            "manifest_sha256": sha_file(manifest_path),
            "seal_sha256": sha_file(complete_path),
            "generation_requests_started": 0,
        }
    except Exception as error:
        state.update(
            {
                "status": "failed-before-generation",
                "failed_at_utc": utc_now(),
                "generation_requests_started": 0,
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            }
        )
        atomic_json(evidence_path, state)
        payload_sha256 = sha_file(evidence_path)
        atomic_write(
            manifest_path,
            f"{payload_sha256}  {evidence_path.name}\n".encode(),
        )
        atomic_json(
            failed_path,
            {
                "schema": SCHEMA,
                "status": "failed-before-generation",
                "sealed_at_utc": utc_now(),
                "evidence_sha256": payload_sha256,
                "manifest_sha256": sha_file(manifest_path),
                "generation_requests_started": 0,
            },
        )
        raise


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


def seal_failed_stage(stage_dir: Path, stage: int, error: Exception) -> dict[str, Any]:
    entries = []
    for path in sorted(stage_dir.rglob("*")):
        if path.is_file() and path.name not in {"SHA256SUMS.failed", "_FAILED"}:
            entries.append((path.relative_to(stage_dir).as_posix(), sha_file(path)))
    manifest = "".join(f"{digest}  {name}\n" for name, digest in entries).encode()
    manifest_path = stage_dir / "SHA256SUMS.failed"
    atomic_write(manifest_path, manifest)
    seal = {
        "schema": SCHEMA,
        "status": "failed-sealed-do-not-reuse",
        "stage": stage,
        "sealed_at_utc": utc_now(),
        "error": f"{type(error).__name__}: {error}",
        "manifest_sha256": sha_file(manifest_path),
        "file_count": len(entries),
        "contains_pre_generation_complete_seal": (
            stage_dir / "_PRE_GENERATION_COMPLETE"
        ).is_file(),
        "contains_pre_generation_failed_seal": (
            stage_dir / "_PRE_GENERATION_FAILED"
        ).is_file(),
        "do_not_reuse": True,
    }
    atomic_json(stage_dir / "_FAILED", seal)
    return seal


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
    cases = []
    try:
        tokenizer, tokenizer_evidence = load_local_tokenizer()
        if tokenizer_evidence != preflight.get("local_tokenizer"):
            raise DiagnosticError("local tokenizer evidence changed after preflight")
        marker_ids, marker_evidence, prompt_gates, pre_generation_seal = (
            run_pre_generation_gates(client, directory, preflight, tokenizer)
        )
        atomic_json(directory / "MARKER_PROBES.json", marker_evidence)
        _, rows = decompress_frozen()
        tiers = {
            n: [row for row in rows if len(row.get("constraints", [])) == n]
            for n in (2, 4, 8)
        }
        preflight_panel = {item["key"]: item for item in preflight["panel"]}
        for case in PANEL:
            prompt = tiers[case.n][case.index]["prompt"]
            cases.append(
                run_case(
                    client,
                    directory,
                    case,
                    prompt,
                    STAGE_SEEDS[stage],
                    tokenizer,
                    marker_ids,
                    preflight_panel[case.key]["local_tokenization"],
                    prompt_gates[case.key],
                )
            )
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
            "prompt_tokenization": "hash-pinned local BF16 tokenizer assets",
            "local_tokenizer_asset_manifest_sha256": LOCAL_ASSET_MANIFEST_SHA256,
            "live_tokenize_endpoint_calls": 0,
            "shadow_prompt_id_equality_required": True,
            "pre_generation_gate_seal": pre_generation_seal,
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
        seal_failed_stage(directory, stage, error)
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
    tokenizer, tokenizer_evidence = load_local_tokenizer()
    local_rendered, local_ids = local_prompt_ids(tokenizer, "Hello")
    if local_ids != [163587, 2482, 163601, 19180, 163586, 163588, 69702, 163601, 163606]:
        raise DiagnosticError("local tokenizer fixture prompt IDs changed")
    original_asset_root = LOCAL_TOKENIZER_ROOT
    with tempfile.TemporaryDirectory(prefix=".tamper-test-", dir=RECOVERY_ROOT) as temp_name:
        tampered_root = Path(temp_name) / "assets"
        shutil.copytree(original_asset_root, tampered_root)
        target = tampered_root / "tokenizer_config.json"
        target.write_bytes(target.read_bytes() + b"\n")
        globals()["LOCAL_TOKENIZER_ROOT"] = tampered_root
        try:
            try:
                verify_local_assets()
            except DiagnosticError as error:
                asset_tamper_failed_closed = "asset changed" in str(error)
            else:
                asset_tamper_failed_closed = False
        finally:
            globals()["LOCAL_TOKENIZER_ROOT"] = original_asset_root
    if not asset_tamper_failed_closed:
        raise DiagnosticError("local tokenizer asset tamper fixture did not fail closed")
    preflight = offline_preflight()
    prompt_text_by_ids = {
        tuple(item["local_tokenization"]["prompt_token_ids"]): item[
            "local_tokenization"
        ]["rendered_prompt"]
        for item in preflight["panel"]
    }
    marker_text_by_ids = {
        tuple(ids): MARKERS[name] for name, ids in EXPECTED_MARKER_IDS.items()
    }

    class FakeDetokenizeClient:
        def __init__(self, fail_first_prompt: bool = False):
            self.paths: list[str] = []
            self.fail_first_prompt = fail_first_prompt
            self.prompt_calls = 0

        def request_json(
            self,
            method: str,
            path: str,
            payload: Any | None = None,
            raw_path: Path | None = None,
        ) -> dict[str, Any]:
            if method != "POST" or path != "/v1/detokenize" or raw_path is not None:
                raise AssertionError("pre-generation fixture attempted a non-detokenize call")
            if not isinstance(payload, dict):
                raise AssertionError("pre-generation fixture omitted detokenize payload")
            self.paths.append(path)
            key = tuple(payload["tokens"])
            if key in prompt_text_by_ids:
                self.prompt_calls += 1
                text = prompt_text_by_ids[key]
                if self.fail_first_prompt and self.prompt_calls == 1:
                    text += "tampered"
            else:
                text = marker_text_by_ids[key]
            response = {"text": text}
            raw = canonical_json_bytes(response)
            return {
                "status": 200,
                "headers": {"content-type": "application/json"},
                "raw_sha256": sha_bytes(raw),
                "raw_length": len(raw),
                "json": response,
            }

    with tempfile.TemporaryDirectory(prefix=".pregen-pass-", dir=RECOVERY_ROOT) as temp_name:
        fake = FakeDetokenizeClient()
        _, _, prompt_gates, pregen_seal = run_pre_generation_gates(
            fake, Path(temp_name), preflight, tokenizer
        )
        if (
            len(fake.paths) != 14
            or len(prompt_gates) != 8
            or pregen_seal["generation_requests_started"] != 0
            or not (Path(temp_name) / "_PRE_GENERATION_COMPLETE").is_file()
        ):
            raise DiagnosticError("pre-generation pass fixture failed")
    with tempfile.TemporaryDirectory(prefix=".pregen-fail-", dir=RECOVERY_ROOT) as temp_name:
        fake = FakeDetokenizeClient(fail_first_prompt=True)
        try:
            run_pre_generation_gates(fake, Path(temp_name), preflight, tokenizer)
        except DiagnosticError:
            pregen_tamper_failed_closed = True
        else:
            pregen_tamper_failed_closed = False
        failed_seal = Path(temp_name) / "_PRE_GENERATION_FAILED"
        if (
            not pregen_tamper_failed_closed
            or not failed_seal.is_file()
            or read_json(failed_seal).get("generation_requests_started") != 0
        ):
            raise DiagnosticError("pre-generation tamper fixture did not fail-seal")
        stage_failure_seal = seal_failed_stage(
            Path(temp_name), 1, DiagnosticError("fixture failure")
        )
        if (
            stage_failure_seal.get("do_not_reuse") is not True
            or stage_failure_seal.get("contains_pre_generation_failed_seal") is not True
            or not (Path(temp_name) / "SHA256SUMS.failed").is_file()
            or not (Path(temp_name) / "_FAILED").is_file()
        ):
            raise DiagnosticError("failed-stage fixture did not seal partial evidence")
    return {
        "schema": SCHEMA,
        "status": "pass",
        "stream": True,
        "nonstream": True,
        "token_mismatch": True,
        "fail_closed": True,
        "four_arm_request_matrix": True,
        "messages_plus_input_ids": True,
        "local_tokenizer_class": tokenizer_evidence["class"],
        "local_tokenizer_asset_manifest_sha256": LOCAL_ASSET_MANIFEST_SHA256,
        "local_prompt_rendered_sha256": sha_bytes(local_rendered.encode()),
        "local_prompt_ids_sha256": sha_bytes(canonical_json_bytes(local_ids)),
        "local_marker_ids": tokenizer_evidence["marker_ids"],
        "asset_tamper_failed_closed": True,
        "panel_tokenization_records_sha256": preflight[
            "panel_tokenization_records_sha256"
        ],
        "pre_generation_gate_fixture_calls": 14,
        "pre_generation_gate_fixture_prompt_count": 8,
        "pre_generation_tamper_failed_closed": True,
        "failed_stage_evidence_sealed": True,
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


def socket_denied_self_test() -> dict[str, Any]:
    original = socket.socket

    def denied(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("offline self-test attempted a socket")

    socket.socket = denied  # type: ignore[assignment]
    try:
        result = fixture_self_test()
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
        "--seal-local-tokenization",
        action="store_true",
        help="offline, socket-denied creation of immutable local-tokenization evidence",
    )
    mode.add_argument(
        "--analyze-only", action="store_true", help="verify and print an already sealed stage"
    )
    parser.add_argument(
        "--endpoint", help="explicit live endpoint origin; never read from environment"
    )
    parser.add_argument("--modal-app-id", help="deployed Modal app ID recorded in provenance")
    parser.add_argument(
        "--expected-runner-sha256",
        help="required live-mode SHA256 pin for this exact attempt-2 runner",
    )
    parser.add_argument("--stage", choices=("1", "2", "auto"), default="auto")
    parser.add_argument("--request-timeout", type=float, default=7200.0)
    parser.add_argument("--readiness-timeout", type=float, default=7200.0)
    parser.add_argument("--readiness-interval", type=float, default=15.0)
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    runner_sha256 = sha_file(Path(__file__).resolve())
    if args.expected_runner_sha256 is not None:
        if not re.fullmatch(r"[0-9a-f]{64}", args.expected_runner_sha256):
            raise DiagnosticError("--expected-runner-sha256 must be 64 lowercase hex characters")
        if args.expected_runner_sha256 != runner_sha256:
            raise DiagnosticError("runner SHA256 does not match --expected-runner-sha256")
    if args.preflight:
        preflight = socket_denied_preflight()
        seal_paths = (
            LOCAL_TOKENIZATION_PATH,
            LOCAL_TOKENIZATION_MANIFEST,
            LOCAL_TOKENIZATION_SEAL,
        )
        if any(path.exists() for path in seal_paths):
            if not all(path.exists() for path in seal_paths):
                raise DiagnosticError("partial local-tokenization seal exists")
            preflight["sealed_local_tokenization"] = verify_sealed_local_tokenization(
                preflight
            )
        print(json.dumps(preflight, indent=2, sort_keys=True))
        return 0
    if args.self_test:
        print(json.dumps(socket_denied_self_test(), indent=2, sort_keys=True))
        return 0
    if args.seal_local_tokenization:
        if args.expected_runner_sha256 is None:
            raise DiagnosticError(
                "--seal-local-tokenization requires --expected-runner-sha256"
            )
        preflight = socket_denied_preflight()
        print(
            json.dumps(
                seal_local_tokenization(preflight),
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.analyze_only:
        if args.stage == "auto":
            raise DiagnosticError("--analyze-only requires --stage 1 or 2")
        print(json.dumps(analyze_stage(int(args.stage)), indent=2, sort_keys=True))
        return 0
    if not args.endpoint:
        raise DiagnosticError("live execution requires explicit --endpoint")
    if args.expected_runner_sha256 is None:
        raise DiagnosticError("live execution requires --expected-runner-sha256")
    if not args.modal_app_id or not re.fullmatch(r"ap-[A-Za-z0-9]+", args.modal_app_id):
        raise DiagnosticError("live execution requires a valid --modal-app-id")
    preflight = socket_denied_preflight()
    preflight["sealed_local_tokenization"] = verify_sealed_local_tokenization(preflight)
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
