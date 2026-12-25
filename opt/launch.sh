#!/usr/bin/env bash
# Launch pinned llama-server container. Optional env JSON via first arg "--env-file" or inline ENV_VARS="K=V K2=V2".
set -euo pipefail
NAME="muse-glimmer-llama-server"
IMAGE="ghcr.io/ggml-org/llama.cpp@sha256:b3bb63b57e7f4b8087380c688aff8c6445df8c3df1cdaf5d35d07d5ea245a575"
MODELS_DIR="/home/sosiristseng/glimmer/models"
DOCKER_ENV=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --env) DOCKER_ENV+=(-e "$2"); shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --) shift; break ;;
    *) break ;;
  esac
done
exec docker run -d \
  --name "$NAME" \
  --restart unless-stopped \
  --gpus all \
  --shm-size 32g \
  -p 0.0.0.0:8080:8080 \
  -v "$MODELS_DIR:/models:ro" \
  "${DOCKER_ENV[@]}" \
  "$IMAGE" \
  "$@"
