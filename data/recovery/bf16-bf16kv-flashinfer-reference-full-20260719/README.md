# BF16/BF16-KV official JFBench runner

This directory contains the conditional official 800-row JFBench runner for
the BF16-weight, BF16-KV, FlashInfer MLA reference endpoint. It is deliberately
separate from both the 50-call gate and all previous evaluation artifacts.

The default mode is live and fail-closed. Before any official request, it
verifies the reviewed gate's complete read-only seal, manifest, external
anchor, exact endpoint/model identity, 50 completed calls, and exact
`PROCEED_TO_OFFICIAL_800_JFBENCH` decision. A missing, rejected, failed,
modified, or differently targeted gate prevents the run.

Generation uses the frozen 800 rows (200 each for n=1,2,4,8), serial
concurrency one, temperature 0.6, top-p 0.95, thinking enabled, and 32,000
maximum tokens. Prompts are messages-only; neither `input_ids` nor a model seed
is sent. Every HTTP-200 JSON response retains its exact raw body, parsed
channels, prompt IDs, output IDs, stop/count evidence, and independent Kimi
parser reconstruction from that same response.

Only transport, non-200, or invalid-JSON delivery failures may retry, up to
three attempts. Empty content, `finish_reason=length`, and other model behavior
are selected on their first complete delivery and never retried. Model,
prompt-ID, count, parser, or forbidden-tool evidence mismatches halt the run
instead of retrying. Each completed tier's target evidence is manifested and
made read-only before per-tier judging.

Judging is generation-disabled and uses the Modal-hosted
`openai/gpt-oss-120b` judge with medium reasoning effort. A hard runtime guard
rejects any target-endpoint call during the judge-only phase. JFBench results,
provenance, judge-network audits, tier audits, and manifests are written below
this directory.

The implementation hash-binds and reuses the validated INT4+DFlash
materialization/judging engine. Some internal inherited schema names therefore
retain the legacy engine prefix; every BF16 artifact additionally carries the
BF16 schema profile and the immutable runtime `CONFIG.json` binds the actual
model, endpoint, gate, deployment, and source hashes.

Offline validation (no sockets):

```bash
cd /home/ec2-user/code/namazu_quality/jfbench
.venv/bin/python data/recovery/bf16-bf16kv-flashinfer-reference-full-20260719/run_bf16_reference_full_eval.py --validate-local
```

Live execution is intentionally just the script without flags. Do not launch
it until the reviewed 50-call gate is positively sealed:

```bash
cd /home/ec2-user/code/namazu_quality/jfbench
.venv/bin/python data/recovery/bf16-bf16kv-flashinfer-reference-full-20260719/run_bf16_reference_full_eval.py
```

The runner is resumable from immutable attempt starts, response envelopes,
raw bodies, final receipts, and first-complete selections. It does not reuse
any response from the 50-call gate.
