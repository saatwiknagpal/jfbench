# BF16/BF16-KV/FlashInfer reference gate

This directory contains a fail-closed, 50-call target-generation gate. It is
not a JFBench score and it never calls a judge.

The frozen panel is:

- six historical empty-final anomalies and two historical controls;
- two duplicate request/evidence canaries (`n2-index041` and `n8-index137`);
- forty SHA-256-ranked samples, ten from each of `n=1,2,4,8`, excluding the
  fixed historical tier indices.

Every successful run makes exactly 50 serial `/v1/chat/completions` calls with
no retries or auxiliary endpoint calls. Requests use temperature `0.6`, top-p
`0.95`, thinking enabled, and `max_tokens=32000`. `seed=42` is retained for
request parity, but deterministic inference is not assumed.

Each raw response, request, parsed channel, exact output-token-ID sequence,
finish reason, stop handling, and parser-boundary reconstruction is retained.
Whitespace differences confined to the reasoning/final boundary are accepted
and labeled; any other parser mismatch is conservatively inconclusive and
fails the gate. The gate also requires every call to stop normally, emit a
reasoning transition, and expose a nonempty final answer.

Offline preparation (uses a socket-denied context):

```bash
VENV=/home/ec2-user/code/namazu_quality/jfbench/.venv/bin/python
$VENV run_bf16_reference_gate.py --preflight
$VENV run_bf16_reference_gate.py --seal-offline
sha256sum run_bf16_reference_gate.py
```

After independent review, the live operator supplies the reviewed hash:

```bash
$VENV run_bf16_reference_gate.py --run \
  --endpoint https://example.modal.direct \
  --model SakanaAI/Namazu-BF16 \
  --expected-runner-sha256 REVIEWED_SHA256
```

The endpoint must be an origin, not an API path. A live run refuses to
overwrite `live-run/`. On success or handled failure, all evidence is sealed
by `SHA256SUMS` plus `_COMPLETE.json` or `_FAILED.json`.

On successful target generation, `live-run/JUDGE_INPUTS.jsonl` is exported and
hash-bound. Official GPT-OSS judging remains a separately sealed post-gate
phase so judge traffic cannot contaminate the target-generation evidence or
the exact 50-call budget.
