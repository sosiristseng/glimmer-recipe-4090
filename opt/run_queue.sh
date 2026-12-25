#!/usr/bin/env bash
set -euo pipefail
cd /home/sosiristseng/glimmer/opt
LOCK=${QUEUE_LOCK:-/tmp/inference-hillclimb.lock}
exec 9>"$LOCK"; flock 9
BENCH=/home/sosiristseng/glimmer/.agents/skills/inference-optimisation/scripts/bench.py
for n in "$@"; do
  echo "=== START $n $(date +%H:%M:%S) ==="
  vfile="vram-$n.tmp"
  rm -f "$vfile"
  (
    peak=0
    while true; do
      pids=$(docker top muse-glimmer-llama-server -eo pid 2>/dev/null | tail -n +2 | tr '\n' ' ' || true)
      if [[ -n "$pids" ]]; then
        m=0
        for p in $pids; do
          pm=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', ' -v p="$p" '$1==p{print $2}' | head -1)
          if [[ "$pm" =~ ^[0-9]+$ ]]; then m=$((m + pm)); fi
        done
        if (( m > peak )); then peak=$m; echo "$peak" > "$vfile"; fi
      fi
      sleep 1
    done
  ) &
  wpid=$!
  python3 "$BENCH" run "configs/$n.json" ${BENCH_FLAGS:-} > "runs-$n.log" 2>&1 || true
  kill "$wpid" 2>/dev/null || true
  wait "$wpid" 2>/dev/null || true
  vpeak=$(cat "$vfile" 2>/dev/null || echo 0)
  rm -f "$vfile"
  python3 /home/sosiristseng/glimmer/opt/parse_timings.py muse-glimmer-llama-server 10m > "timings-$n.txt" 2>&1 || true
  echo "  vram_peak_mib=$vpeak ($(awk -v v="$vpeak" 'BEGIN{printf "%.2f GiB", v/1024}'))" >> "timings-$n.txt"
  if (( vpeak > 23859 )); then
    echo "  FLAG: VRAM_CAP_EXCEEDED ($vpeak MiB > 23859 MiB = 23.3 GiB)" >> "timings-$n.txt"
  fi
  if [[ "${GREEDY_PROBE:-0}" == "1" ]]; then
    python3 /home/sosiristseng/glimmer/opt/probe_greedy.py http://127.0.0.1:8080 "greedy-$n.json" 384 >> "timings-$n.txt" 2>&1 || true
  fi
  echo "=== DONE $n $(date +%H:%M:%S) ==="
  grep -E '"(c1_decode|c2_aggregate|c4_aggregate|prefill_4096|prefill_32768|ttft_short_ms|startup_s|mem_peak_gib|flags|error|ok)"' "runs-$n.log" || true
  cat "timings-$n.txt" || true
done
echo "QUEUE_COMPLETE $@"