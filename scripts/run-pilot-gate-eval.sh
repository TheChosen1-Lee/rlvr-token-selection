#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
RUN="${RUN:-$PROJECT_DIR/runs/test3060-b32-s17}"
CONFIG="${CONFIG:-configs/test-3060-b32.json}"

cd "$PROJECT_DIR"
if [[ -z "${HF_HOME:-}" && -d /hy-tmp/rlvr-cache ]]; then
  export HF_HOME=/hy-tmp/rlvr-cache
else
  export HF_HOME="${HF_HOME:-$PROJECT_DIR/.hf_cache}"
fi
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_HUB_OFFLINE=1

python -m rlvr --config "$CONFIG" eval --run "$RUN" --update 0 \
  --split dev --limit 256 --samples 2 --out "$RUN/dev-P0-batched.jsonl"

python -m rlvr --config "$CONFIG" eval --run "$RUN" --update 48 \
  --split dev --limit 256 --samples 2 --out "$RUN/dev-P48-batched.jsonl"

python -m rlvr --config "$CONFIG" compare --level 0.8 \
  --left "$RUN/dev-P48-batched.jsonl" --right "$RUN/dev-P0-batched.jsonl"

python -m rlvr --config "$CONFIG" probe --run "$RUN" \
  --updates 24 36 48 --batches 4 --out "$RUN/probe-batched.json"
