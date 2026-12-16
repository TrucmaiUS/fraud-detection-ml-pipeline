#!/bin/sh
# Opt-in Linux/WSL Docker observer; existing Make/CLI behavior is unchanged.
set -eu
action="${1:-run}"
if [ "$#" -gt 0 ]; then shift; fi
case "$action" in check|demo|run) ;; *) printf '%s\n' 'Usage: scripts/terminal.sh check|demo|run [observer options]' >&2; exit 2;; esac
repo_path=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)
model_path=$(realpath -- "${MODEL_DIR:-artifacts/releases/ua-major-i00-v1}")
output_path=$(realpath -m -- "${OUTPUT_ROOT:-outputs}")
case "$output_path/" in "$model_path/"*) printf '%s\n' 'Output root must not be inside the model directory.' >&2; exit 2;; esac
mkdir -p -- "$output_path"
# Keep arguments separate, including user options and paths with spaces.
run_docker() {
    if [ "$action" = run ]; then
        input_path=$(realpath -- "${INPUT_FILE:-data/stream_sessions.csv}")
        set -- --mount "type=bind,source=$input_path,target=/input/$(basename -- "$input_path"),readonly" "$@"
    fi
    if [ -t 0 ] && [ -t 1 ] && [ "${TERM:-dumb}" != dumb ]; then
        set -- -it -e "TERM=$TERM" "$@"
    fi
    exec docker run --rm --init --platform linux/amd64 --cpus=1 \
      --mount "type=bind,source=$repo_path,target=/code,readonly" \
      --mount "type=bind,source=$model_path,target=/models,readonly" \
      --mount "type=bind,source=$output_path,target=/outputs" -e PYTHONPATH=/code/src:/code \
      -e "TERMINAL_HOST_OUTPUT_ROOT=$output_path" -e NO_COLOR "$@"
}
# Build module arguments first; bind-mount switches are added before the image.
module_run() {
    if [ "$action" = run ]; then set -- --input "/input/$(basename -- "${INPUT_FILE:-data/stream_sessions.csv}")" "$@"; fi
    run_docker "${SERVING_IMAGE:-fraud-pipeline-serving:a22}" python -m fraud_pipeline.terminal "$action" \
      --model-dir /models --output-root /outputs "$@"
}
module_run "$@"
