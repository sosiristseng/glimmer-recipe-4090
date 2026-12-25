#!/usr/bin/env bash
set -euo pipefail
cd /home/sosiristseng/glimmer/opt
LOCK=${QUEUE_LOCK:-/tmp/inference-hillclimb.lock}
exec 9>"$LOCK"; flock 9

BENCH=/home/sosiristseng/glimmer/.agents/skills/inference-optimisation/scripts/bench.py
OUT_LOG="ndraft-stage2.log"
: > "$OUT_LOG"

for spec in "$@"; do
  tag="${spec%%:*}"
  nd="${spec##*:}"
  cfg_name="iq4xs-nouni-512k-b1024-ub1024-nd${tag}"
  # Ensure config exists
  if [[ ! -f "configs/${cfg_name}.json" ]]; then
    python3 - "configs/iq4xs-nouni-512k-b1024-ub1024.json" "configs/${cfg_name}.json" "$cfg_name" "$nd" <<'PY'
import json, sys
base_path, out_path, name, nd = sys.argv[1:]
cfg = json.load(open(base_path))
cfg["name"] = name
for key in ("launch", "server_args"):
    arr = cfg[key]
    i = arr.index("--spec-draft-n-max")
    arr[i + 1] = str(nd)
json.dump(cfg, open(out_path, "w"), indent=2)
PY
  fi

  # Wait briefly if a LAN request is active before stopping
  busy=$(curl -sf http://127.0.0.1:8080/slots | python3 -c 'import sys,json; print(int(any(s.get("is_processing") for s in json.load(sys.stdin))))' 2>/dev/null || echo 0)
  if [[ "$busy" != "0" ]]; then
    echo "ABORT: server busy before $cfg_name" | tee -a "$OUT_LOG"
    exit 2
  fi

  echo "=== START $cfg_name (N_DRAFT=$nd) $(date +%H:%M:%S) ===" | tee -a "$OUT_LOG"
  ./stop.sh muse-glimmer-llama-server >/dev/null 2>&1 || true
  sleep 1

  vfile="vram-${cfg_name}.tmp"
  ffile="free-${cfg_name}.tmp"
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

  python3 "$BENCH" run "configs/${cfg_name}.json" > "runs-${cfg_name}.log" 2>&1 || true
  python3 /home/sosiristseng/glimmer/opt/probe_ndraft.py http://127.0.0.1:8080 "$nd" "ndraft-s2-${tag}.json" 384 > "gp-s2-${tag}.txt" 2>&1 || true

  kill "$wpid" 2>/dev/null || true
  wait "$wpid" 2>/dev/null || true
  vpeak=$(cat "$vfile" 2>/dev/null || echo 0)
  fmin=$(cat "$ffile" 2>/dev/null || echo 0)
  rm -f "$vfile" "$ffile"

  echo "=== DONE $cfg_name $(date +%H:%M:%S) ===" | tee -a "$OUT_LOG"
  grep -E '"(c1_decode|c2_aggregate|c2_per_stream|prefill_4096|prefill_32768|ttft_short_ms|startup_s|mem_peak_gib|flags|error|ok)"' "runs-${cfg_name}.log" | tee -a "$OUT_LOG" || true
  cat "gp-s2-${tag}.txt" | tee -a "$OUT_LOG" || true
  echo "  gpu_used_peak_mib=$vpeak gpu_free_min_mib=$fmin" | tee -a "$OUT_LOG"

  logtmp="docker-s2-${cfg_name}.tmp"
  docker logs muse-glimmer-llama-server >"$logtmp" 2>&1 || true
  python3 - "$logtmp" <<'PY' | tee -a "$OUT_LOG"
import re, statistics, sys
txt = open(sys.argv[1], errors="replace").read()
tasks = {}
for line in txt.splitlines():
    m = re.search(r"id\s+(\d+)\s*\|\s*task\s+(\d+)\s*\|\s*eval time =\s*([\d.]+) ms /\s*(\d+) tokens.*?([\d.]+) tokens per second", line)
    if m:
        tasks.setdefault((int(m.group(1)), int(m.group(2))), {})["eval"] = (int(m.group(4)), float(m.group(3)), float(m.group(5)))
    m = re.search(r"id\s+(\d+)\s*\|\s*task\s+(\d+)\s*\|\s*draft acceptance =\s*([\d.]+)\s*\(\s*(\d+) accepted /\s*(\d+) generated\),\s*mean len =\s*([\d.]+)", line)
    if m:
        tasks.setdefault((int(m.group(1)), int(m.group(2))), {})["spec"] = (float(m.group(3)), int(m.group(4)), int(m.group(5)), float(m.group(6)))
full = [(k[1], v["eval"][0], v["eval"][1], v["eval"][2], v["spec"]) for k, v in sorted(tasks.items(), key=lambda kv: kv[0][1]) if "eval" in v and "spec" in v and v["eval"][0] >= 100]
def fmt(label, rows):
    if not rows: return f"{label}: none"
    tgs = [r[3] for r in rows]
    mls = [r[4][3] for r in rows]
    accs = [r[4][0] for r in rows]
    steps = [r[2] / (r[1] / r[4][3]) for r in rows]
    return f"{label}({len(rows)}): tg={statistics.median(tgs):.2f} step={statistics.median(steps):.2f}ms len={statistics.median(mls):.3f} acc={statistics.median(accs):.4f}"
print(f"  LOG total={len(full)} | {fmt('bench_c1', full[:6])} | {fmt('bench_c2', full[6:8])} | {fmt('gp_c1', full[8:14])} | {fmt('gp_c2', full[14:])}")
PY
  rm -f "$logtmp"
done
echo "NDRAFT_STAGE2_COMPLETE" | tee -a "$OUT_LOG"
