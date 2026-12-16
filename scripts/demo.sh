#!/bin/sh
# Linux/WSL equivalent. The optional ignored file contains trusted local shell settings.
set -eu
repo_path=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)
if [ -f "$repo_path/.demo.local.env" ]; then . "$repo_path/.demo.local.env"; fi
image=${DEMO_IMAGE:-fraud-pipeline-serving:a24}
command -v docker >/dev/null 2>&1 || { printf '%s\n' 'Demo: install/start Docker with Linux containers.' >&2; exit 2; }
[ "$(docker info --format '{{.OSType}}/{{.Architecture}}' 2>/dev/null)" = linux/x86_64 ] || { printf '%s\n' 'Demo: start the Linux x86-64 Docker engine.' >&2; exit 2; }
if ! docker image inspect "$image" >/dev/null 2>&1; then
    printf '%s\n' 'Preparing the pinned serving image (first use only)...'
    docker build --platform linux/amd64 --target serving -t "$image" "$repo_path"
fi
[ "$(docker image inspect --format '{{.Os}}/{{.Architecture}}' "$image")" = linux/amd64 ] || { printf '%s\n' 'Demo: rebuild the Linux/amd64 serving target.' >&2; exit 2; }
resolve() { case "$1" in /*) realpath -m -- "$1";; *) realpath -m -- "$repo_path/$1";; esac; }
model_path=$(resolve "${DEMO_MODEL_DIR:-artifacts/releases/ua-major-i00-v1}")
input_path=$(resolve "${DEMO_INPUT_FILE:-data/stream_sessions.csv}")
output_path=$(resolve "${DEMO_OUTPUT_ROOT:-outputs}")
for name in model.joblib manifest.json feature_schema.json; do
    [ -f "$model_path/$name" ] || { printf 'Demo: missing model artifact %s\n' "$name" >&2; exit 2; }
done
case "$output_path/" in "$model_path/"*) printf '%s\n' 'Demo: output overlaps model.' >&2; exit 2;; esac
case "$model_path/" in "$output_path/"*) printf '%s\n' 'Demo: output contains model.' >&2; exit 2;; esac
case "$input_path/" in "$output_path/"*) printf '%s\n' 'Demo: output overlaps input.' >&2; exit 2;; esac
mkdir -p -- "$output_path"
if [ "$#" -eq 0 ]; then set -- menu; fi
action=$1
if [ -n "${DEMO_PROFILE_DIR:-}" ] && { [ "$action" = menu ] || [ "$action" = monitoring ]; }; then
    profile_path=$(resolve "$DEMO_PROFILE_DIR")
    if [ -d "$profile_path" ] && [ -n "${DEMO_PROFILE_MANIFEST_SHA256:-}" ] && [ -n "${DEMO_REFERENCE_ID:-}" ]; then
        set -- "$@" --profile-dir /reference --profile-manifest-sha256 "$DEMO_PROFILE_MANIFEST_SHA256" --reference-id "$DEMO_REFERENCE_ID"
    elif [ "$action" = monitoring ]; then
        printf '%s\n' 'Demo: configure the trusted profile directory and both pins in .demo.local.env (LF line endings).' >&2; exit 2
    else profile_path=''
    fi
fi
run_docker() {
    if [ -n "${profile_path:-}" ]; then set -- --mount "type=bind,source=$profile_path,target=/reference,readonly" "$@"; fi
    if [ -f "$input_path" ]; then set -- --mount "type=bind,source=$input_path,target=/input/stream.csv,readonly" "$@"; fi
    if [ -t 0 ] && [ -t 1 ]; then set -- -it -e "TERM=${TERM:-xterm-256color}" "$@"; fi
    exec docker run --rm --init --platform linux/amd64 --cpus=1 \
        --mount "type=bind,source=$repo_path,target=/code,readonly" \
        --mount "type=bind,source=$model_path,target=/models,readonly" \
        --mount "type=bind,source=$output_path,target=/outputs" \
        -e PYTHONPATH=/code/src:/code -e NO_COLOR "$@"
}
run_docker "$image" python -m fraud_pipeline.presentation "$@"
