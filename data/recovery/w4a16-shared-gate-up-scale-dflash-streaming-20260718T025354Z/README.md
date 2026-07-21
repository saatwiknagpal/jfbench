# W4A16 shared-scale DFlash frozen JFBench runner

Scientific label: **NVFP4 W4A16 shared gate/up-scale control + DFlash — not independent gate/up scales.**

This directory is predeployment-only. It is not launch-ready until the W4A16
artifact audit passes, the 4×B200 endpoint is deployed, and an exact-model smoke
test passes. The runner intentionally refuses to create its runtime `CONFIG`,
`STATE`, PID records, result directory, or contact the endpoint while
`DEPLOYMENT_PROVENANCE.json` is absent or incomplete.

## Offline validation

From `/home/ec2-user/code/namazu_quality/jfbench`:

```bash
PYTHONPATH=src .venv/bin/python \
  data/recovery/w4a16-shared-gate-up-scale-dflash-streaming-20260718T025354Z/run_w4a16_sharedscale_dflash_streaming_eval.py \
  --validate-local
```

This validation reads only local files. It checks the frozen dataset, runner,
corrected serve file, predeployment configuration, and incomplete provenance
template. It does not validate a deployment and is not launch authorization.

## Required post-deploy evidence

After deployment, copy `DEPLOYMENT_PROVENANCE.template.json` to
`DEPLOYMENT_PROVENANCE.json` and replace every null with verified evidence. The
normal runner requires and pins all of the following before its first endpoint
call:

- Artifact: `modal-labs` / `cust-sakana`, exact volume name and volume-absolute
  checkpoint path, plus the local artifact-audit record path, SHA256, and
  `audit_status: pass`.
- Source: exact serve path and SHA256
  `a0910e75971c0019655f83c47354b7f08bc2bfef02abb26213aa1e4b10c01e86`,
  branch `kimi-b200-w4a16-dflash-grammar-fp32router`, and commit
  `64310d6321e67b1e27b4654f93044134f0d66908`.
- Deployment: Modal app ID, deployment URL/time, exact endpoint/model, 4×B200
  with TP=4, all required Marlin/ModelOpt flags, and confirmation that
  `SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION` is disabled/removed.
- Smoke: local immutable smoke record path and SHA256, `status: pass`, and the
  sole served model ID `SakanaAI/Namazu-NVFP4-W4A16`.

The frozen evaluation contract is 200 examples per tier for n=1/2/4/8,
temperature 0.6, top-p 0.95, thinking enabled, max tokens 32,000, concurrency
8, and Modal `openai/gpt-oss-120b` judging with reasoning effort medium and a
1,200-second judge timeout.
