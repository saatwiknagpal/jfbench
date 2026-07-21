# W4A16 FP32-bias target-only semantic canary

This is the only semantic gate to run immediately after the isolated endpoint
starts. It does not deploy or mutate a checkpoint.

The runner verifies endpoint identity, then sends the prior exact no-thinking
request twice. Both responses must be exactly `Tokyo | 56`, must stop normally,
and must contain no reasoning. If either fails, the runner writes `_FAILED.json`
and does not send the thinking probe.

Only two passing replays unlock one deterministic thinking request. That probe
must have nonempty parsed reasoning and final content exactly `42`, with no
thinking tags leaking into final content. Success writes `_COMPLETE.json`; all
other outcomes write `_FAILED.json`. Each request body, raw response body, and
their exact SHA-256 values are retained with a `SHA256SUMS` manifest.

Offline checks (no network):

```bash
python jfbench/data/recovery/w4a16-fp32bias-target-only-canary-20260719/run_canary.py \
  --self-test
python -m pytest -q \
  jfbench/data/recovery/w4a16-fp32bias-target-only-canary-20260719/test_canary_offline.py
```

Reviewed live invocation after deployment:

```bash
python jfbench/data/recovery/w4a16-fp32bias-target-only-canary-20260719/run_canary.py \
  --endpoint https://REVIEWED-ENDPOINT.modal.direct
```

Do not launch a benchmark unless this runner exits zero and the run directory
contains `_COMPLETE.json`.
