# INT4+DFlash frozen JFBench runner

`run_int4_dflash_streaming_eval.py` is the clean runner for the exact frozen
800-example JFBench evaluation of `SakanaAI/Namazu-INT4` served by the DFlash
endpoint. It covers 200 ordered examples for each of `n=1,2,4,8`.

The runner is deliberately fail-closed and resumable. It locks the run
directory, requires an exclusive idle target, stores immutable attempt and
first-success selection records, judges each completed tier with generation
disabled, validates all mappings and scores, and seals final tier artifacts
with SHA256 manifests.

Local validation (no endpoint call):

```bash
cd /home/ec2-user/code/namazu_quality/jfbench
.venv/bin/python data/recovery/int4-dflash-streaming-20260717T2100Z/run_int4_dflash_streaming_eval.py --validate-local
```

Execution (intentionally not run during construction):

```bash
cd /home/ec2-user/code/namazu_quality/jfbench
.venv/bin/python -u data/recovery/int4-dflash-streaming-20260717T2100Z/run_int4_dflash_streaming_eval.py
```

Final artifacts are written under
`data/benchmark_results/kimi-k2.6-int4-dflash-frozen-v3-seed42/`.
