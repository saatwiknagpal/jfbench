#!/usr/bin/env python3
"""Small A/B: does repetition/frequency penalty curb known NVFP4 loop prompts?"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE_URL = (
    "https://modal-labs-cust-sakana--namazu-nvfp4-dflash-server."
    "us-west.modal.direct"
)
MODEL = "SakanaAI/Namazu-NVFP4"
RUN_DIR = Path(__file__).resolve().parent
CASES_PATH = RUN_DIR / "cases.json"
OUT_PATH = RUN_DIR / "results.jsonl"

# Cap below 32k so the diag finishes quickly; loops usually appear early.
MAX_TOKENS = 4096
TEMPERATURE = 0.6
TOP_P = 0.95

CONDITIONS: list[dict[str, Any]] = [
    {"name": "baseline", "extra": {}},
    {"name": "frequency_penalty_0.3", "extra": {"frequency_penalty": 0.3}},
    {"name": "frequency_penalty_0.6", "extra": {"frequency_penalty": 0.6}},
    {"name": "presence_penalty_0.3", "extra": {"presence_penalty": 0.3}},
    {"name": "repetition_penalty_1.1", "extra": {"repetition_penalty": 1.1}},
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def wait_ready(timeout_s: int = 2400) -> None:
    deadline = time.time() + timeout_s
    last = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/v1/models", timeout=30) as resp:
                last = resp.status
                if resp.status == 200:
                    body = json.load(resp)
                    ids = [x.get("id") for x in body.get("data", [])]
                    if ids == [MODEL]:
                        print(f"READY models={ids}", flush=True)
                        return
                    raise RuntimeError(f"unexpected models: {ids}")
        except Exception as exc:
            last = str(exc)
        print(f"waiting for endpoint... {last}", flush=True)
        time.sleep(20)
    raise TimeoutError(f"endpoint not ready after {timeout_s}s: {last}")


def classify(text: str) -> dict[str, Any]:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    lc = Counter(ln.strip() for ln in lines)
    top_line_frac = (lc.most_common(1)[0][1] / len(lines)) if lines else 0.0
    max_run = 1
    cur = 1
    stripped = [ln.strip() for ln in lines]
    for a, b in zip(stripped, stripped[1:]):
        cur = cur + 1 if a == b else 1
        max_run = max(max_run, cur)
    n = 40
    if len(text) >= n * 5:
        grams = [text[i : i + n] for i in range(len(text) - n + 1)]
        ngram_frac = Counter(grams).most_common(1)[0][1] / len(grams)
    else:
        ngram_frac = 0.0
    headers = re.findall(r"^\*\*[^*]{3,80}\*\*", text, flags=re.M)
    hdr_frac = (
        Counter(headers).most_common(1)[0][1] / len(headers) if len(headers) >= 8 else 0.0
    )
    window = 200
    if len(text) >= window * 2:
        step = window // 2
        wins = [text[i : i + window] for i in range(0, len(text) - window + 1, step)]
        compression = len(set(wins)) / len(wins) if wins else 1.0
    else:
        compression = 1.0
    labels: list[str] = []
    if max_run >= 8 or top_line_frac >= 0.25 or ngram_frac >= 0.12:
        labels.append("hard_repeat")
    if hdr_frac >= 0.25 and len(headers) >= 8:
        labels.append("header_cycle")
    if compression <= 0.35 and len(text) > 2000:
        labels.append("low_compression")
    degenerate = bool(labels)
    return {
        "degenerate": degenerate,
        "labels": labels,
        "char_len": len(text),
        "top_line_frac": round(top_line_frac, 4),
        "max_identical_run": max_run,
        "ngram_frac": round(ngram_frac, 4),
        "hdr_frac": round(hdr_frac, 4),
        "compression": round(compression, 4),
    }


def chat(prompt: str, extra: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_tokens": MAX_TOKENS,
        "n": 1,
        "chat_template_kwargs": {"thinking": True},
        "stream": False,
        **extra,
    }
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=1800) as resp:
            body = json.load(resp)
            http_status = resp.status
    except Exception as exc:
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_s": round(time.monotonic() - started, 2),
            "request_extra": extra,
        }
    choice = (body.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    finish = choice.get("finish_reason")
    usage = body.get("usage") or {}
    combined = (content or "") + "\n" + (reasoning or "")
    stats = classify(reasoning if reasoning.strip() else content)
    return {
        "ok": True,
        "http_status": http_status,
        "elapsed_s": round(time.monotonic() - started, 2),
        "request_extra": extra,
        "finish_reason": finish,
        "usage": usage,
        "content_len": len(content or ""),
        "reasoning_len": len(reasoning or ""),
        "empty_final": not bool((content or "").strip()),
        "stats": stats,
        "content_head": (content or "")[:300],
        "reasoning_head": (reasoning or "")[:400],
        "reasoning_tail": (reasoning or "")[-400:],
        "combined_len": len(combined),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-wait", action="store_true")
    parser.add_argument("--max-cases", type=int, default=4)
    args = parser.parse_args()
    cases = json.loads(CASES_PATH.read_text())[: args.max_cases]
    if not args.skip_wait:
        wait_ready()
    # smoke
    smoke = chat("Reply with exactly OK.", {})
    print("SMOKE", {k: smoke.get(k) for k in ("ok", "error", "finish_reason", "content_len")}, flush=True)
    if not smoke.get("ok"):
        raise SystemExit(f"smoke failed: {smoke}")

    OUT_PATH.write_text("")
    summary: list[dict[str, Any]] = []
    for case in cases:
        case_id = f"n{case['n']}-idx{case['idx']}"
        print(f"\n=== CASE {case_id} hist_chars={case['chars']} labels={case['labels']} ===", flush=True)
        for cond in CONDITIONS:
            print(f"  -> {cond['name']} ...", flush=True)
            result = chat(case["prompt"], cond["extra"])
            row = {
                "schema": "nvfp4-rep-penalty-diag-v1",
                "completed_at_utc": utc_now(),
                "case_id": case_id,
                "n": case["n"],
                "idx": case["idx"],
                "historical_labels": case["labels"],
                "historical_chars": case["chars"],
                "condition": cond["name"],
                "max_tokens": MAX_TOKENS,
                "temperature": TEMPERATURE,
                "top_p": TOP_P,
                **result,
            }
            with OUT_PATH.open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if result.get("ok"):
                st = result["stats"]
                print(
                    f"     finish={result['finish_reason']} empty_final={result['empty_final']} "
                    f"reason_len={result['reasoning_len']} content_len={result['content_len']} "
                    f"degen={st['degenerate']} labels={st['labels']} "
                    f"comp={st['compression']} top_line={st['top_line_frac']} "
                    f"elapsed={result['elapsed_s']}s",
                    flush=True,
                )
                summary.append(
                    {
                        "case_id": case_id,
                        "condition": cond["name"],
                        "degenerate": st["degenerate"],
                        "empty_final": result["empty_final"],
                        "finish": result["finish_reason"],
                        "reasoning_len": result["reasoning_len"],
                        "labels": st["labels"],
                    }
                )
            else:
                print(f"     FAIL {result.get('error')}", flush=True)
                summary.append(
                    {
                        "case_id": case_id,
                        "condition": cond["name"],
                        "error": result.get("error"),
                    }
                )

    (RUN_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\nSUMMARY", flush=True)
    for case_id in sorted({s["case_id"] for s in summary}):
        print(f"  {case_id}:", flush=True)
        for s in summary:
            if s["case_id"] != case_id:
                continue
            if "error" in s:
                print(f"    {s['condition']}: ERROR {s['error']}", flush=True)
            else:
                print(
                    f"    {s['condition']}: degen={s['degenerate']} empty={s['empty_final']} "
                    f"finish={s['finish']} reason_len={s['reasoning_len']} labels={s['labels']}",
                    flush=True,
                )
    print(f"wrote {OUT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
