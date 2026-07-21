# BF16 reference gate — reviewed attempt 2

Use only `run_bf16_reference_gate_v2.py` in this directory. It hash-binds the
preserved v1 implementation at `../run_bf16_reference_gate.py` and fixes the
three independent-review blockers in v1:

- `gate.proceed=false` is sealed as a completed rejection, exits nonzero, and
  never exports `JUDGE_INPUTS.jsonl`;
- `<|tool_calls_section_begin|>` anywhere in the effective decoded output is
  forbidden because requests set `tool_choice=none`;
- live evidence receives a standalone verifier, mode `0444` files / `0555`
  directories, and a write-once `LIVE_ANCHOR.json` outside `live-run/`.

The local evidence is tamper-evident, not cryptographically immutable. A local
owner can change permissions and rewrite the files plus hashes. For true
independent anchoring, copy the printed SHA-256 of `LIVE_ANCHOR.json` to an
append-only or remote system immediately after the run.

Offline preparation opens no sockets:

```bash
PY=/home/ec2-user/code/namazu_quality/jfbench/.venv/bin/python
$PY run_bf16_reference_gate_v2.py --preflight
$PY run_bf16_reference_gate_v2.py --seal-offline
sha256sum run_bf16_reference_gate_v2.py
```

After independent review, run with the exact reviewed SHA:

```bash
$PY run_bf16_reference_gate_v2.py --run \
  --endpoint https://example.modal.direct \
  --model SakanaAI/Namazu-BF16-BF16KV-Reference \
  --expected-runner-sha256 REVIEWED_SHA256
```

Interpret process state and seal together:

- proceed: exit `0`, `_COMPLETE.json`, and judge-input export present;
- completed rejection: nonzero exit, `_REJECTED.json`, no judge-input export;
- execution failure: nonzero exit, `_FAILED.json`, no judge-input export.

Verify the sealed live evidence without opening a socket:

```bash
$PY run_bf16_reference_gate_v2.py --verify-seal
sha256sum LIVE_ANCHOR.json
```

The full 800-row JFBench and its Modal-hosted GPT-OSS judge remain separate
post-gate phases and may begin only after a verified proceed outcome.
