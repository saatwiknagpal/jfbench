#!/usr/bin/env bash
set -euo pipefail

run_dir="/home/ec2-user/code/namazu_quality/jfbench/data/recovery/bf16-streaming-n248-20260717T102315Z"
project_dir="/home/ec2-user/code/namazu_quality/jfbench"
runner="$run_dir/run_bf16_streaming_eval.py"
python="$project_dir/.venv/bin/python"
target_models_url="https://modal-labs-cust-sakana--namazu-bf16-8xb300-jfbench-server.us-west.modal.direct/v1/models"
judge_models_url="https://modal-labs-saatwik-dev--ep-gpt-oss-120b-server.us-west.modal.direct/v1/models"
target_model="SakanaAI/Namazu-BF16"
judge_model="openai/gpt-oss-120b"

exec 9>"$run_dir/resume-watcher.lock"
if ! flock -n 9; then
    printf '%s watcher already active; exiting\n' "$(date -u --iso-8601=seconds)"
    exit 0
fi

wait_for_model() {
    local label="$1"
    local url="$2"
    local expected_model="$3"
    local body

    while true; do
        body="$(curl --fail --silent --show-error --max-time 30 "$url" 2>/dev/null || true)"
        if [[ -n "$body" ]] && jq -e --arg model "$expected_model" \
            '.data | type == "array" and any(.id == $model)' \
            >/dev/null 2>&1 <<<"$body"; then
            printf '%s %s ready with exact model %s\n' \
                "$(date -u --iso-8601=seconds)" "$label" "$expected_model"
            return 0
        fi
        printf '%s waiting for %s exact model %s\n' \
            "$(date -u --iso-8601=seconds)" "$label" "$expected_model"
        sleep 30
    done
}

wait_for_model "BF16 target" "$target_models_url" "$target_model"
wait_for_model "JFBench judge" "$judge_models_url" "$judge_model"

printf '%s launching resumable BF16 runner %s\n' \
    "$(date -u --iso-8601=seconds)" "$runner"
cd "$project_dir"
exec "$python" -u "$runner"
