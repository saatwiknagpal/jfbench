# NVFP4+DFlash 64k frozen JFBench re-eval

Re-run of the seed42 NVFP4 DFlash setup with:
- `max_tokens=64000` (was 32000)
- four warm `namazu-nvfp4-dflash` containers (4xB200 each)
- client concurrency 96

Frozen dataset and Modal GPT-OSS judge match the other internal frozen runs.

```bash
cd /home/ec2-user/code/namazu_quality/jfbench
.venv/bin/python data/recovery/nvfp4-dflash-64k-streaming-20260721T0326Z/run_nvfp4_dflash_64k_streaming_eval.py --validate-local
.venv/bin/python -u data/recovery/nvfp4-dflash-64k-streaming-20260721T0326Z/run_nvfp4_dflash_64k_streaming_eval.py
```
