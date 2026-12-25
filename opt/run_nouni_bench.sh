#!/usr/bin/env bash
set -euo pipefail
cd /home/sosiristseng/glimmer/opt
LOCK=${QUEUE_LOCK:-/tmp/inference-hillclimb.lock}
exec 9>"$LOCK"; flock 9
BENCH=/home/sosiristseng/glimmer/.agents/skills/inference-optimisation/scripts/bench.py
for n in "$@"; do
  echo "=== START $n $(date +%H:%M:%S) ==="
  vfile="vram-$n.tmp"
  ffile="free-$n.tmp"
  rm -f "$vfile" "$ffile"
  (
    peak=0
    minfree=999999
    while true; do
      line=$(nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 || true)
      if [[ -n "$line" ]]; then
        u=$(echo "$line" | awk -F', ' '{print $1}')
        f=$(echo "$line" | awk -F', ' '{print $2}')
        if [[ "$u" =~ ^[0-9]+$ ]] && (( u > peak )); then peak=$u; echo "$peak" > "$vfile"; fi
        if [[ "$f" =~ ^[0-9]+$ ]] && (( f < minfree )); then minfree=$f; echo "$minfree" > "$ffile"; fi
      fi
      sleep 1
    done
  ) &
  wpid=$!
  python3 "$BENCH" run "configs/$n.json" > "runs-$n.log" 2>&1 || true
  python3 /home/sosiristseng/glimmer/opt/probe_greedy.py http://127.0.0.1:8080 "greedy-$n.json" 384 > "gp-$n.txt" 2>&1 || true
  kill "$wpid" 2>/dev/null || true
  wait "$wpid" 2>/dev/null || true
  vpeak=$(cat "$vfile" 2>/dev/null || echo 0)
  fmin=$(cat "$ffile" 2>/dev/null || echo 0)
  rm -f "$vfile" "$ffile"
  python3 /home/sosiristseng/glimmer/opt/parse_timings.py muse-glimmer-llama-server 10m > "timings-$n.txt" 2>&1 || true
  echo "  gpu_used_peak_mib=$vpeak gpu_free_min_mib=$fmin" >> "timings-$n.txt"
  cat "gp-$n.txt" >> "timings-$n.txt"
  echo "=== DONE $n $(date +%H:%M:%S) ==="
  grep -E '"(c1_decode|c2_aggregate|prefill_4096|prefill_32768|ttft_short_ms|startup_s|mem_peak_gib|flags|error|ok)"' "runs-$n.log" || true
  cat "timings-$n.txt" || true
done
echo "NOUNI_BENCH_COMPLETE"
