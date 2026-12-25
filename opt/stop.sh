#!/usr/bin/env bash
set -euo pipefail
NAME="${1:-muse-glimmer-llama-server}"
if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
  docker stop -t 60 "$NAME" >/dev/null 2>&1 || true
  docker rm "$NAME" >/dev/null 2>&1 || true
fi
