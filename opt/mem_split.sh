#!/usr/bin/env bash
# Print "vram_bytes ram_bytes" for a containerised NVIDIA server.
set -euo pipefail
c=${1:?container name}
pids=$(docker top "$c" -eo pid 2>/dev/null | tail -n +2 | tr '\n' ' ')
[ -z "$pids" ] && { echo "0 0"; exit 0; }
cid=$(docker inspect -f '{{.Id}}' "$c" 2>/dev/null || true)
cg=$(ls -d /sys/fs/cgroup/system.slice/docker-"$cid".scope /sys/fs/cgroup/docker/"$cid" 2>/dev/null | head -1 || true)
anon=$(awk '/^anon /{print $2}' "$cg/memory.stat" 2>/dev/null || echo 0)
gpu=0
for p in $pids; do
  m=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F', ' -v p="$p" '$1==p{print $2}')
  gpu=$((gpu + ${m:-0} * 1048576))
done
echo "$gpu ${anon:-0}"
