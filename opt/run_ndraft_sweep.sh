#!/usr/bin/env bash
set -euo pipefail
cd /home/sosiristseng/glimmer/opt
LOCK=${QUEUE_LOCK:-/tmp/inference-hillclimb.lock}
exec 9>"$LOCK"; flock 9

BASE_CFG="configs/iq4xs-nouni-512k-b1024-ub1024.json"
OUT_LOG="ndraft-stage1.log"
: > "$OUT_LOG"

make_cfg() {
  local name="$1"
  local nd="$2"
  python3 - "$BASE_CFG" "configs/${name}.json" "$name" "$nd" <<'PY'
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
}

run_one() {
  local tag="$1"
  local nd="$2"
  local cfg_name="iq4xs-nouni-512k-b1024-ub1024-nd${tag}"
  make_cfg "$cfg_name" "$nd"
  echo "=== START $cfg_name (N_DRAFT=$nd) $(date +%H:%M:%S) ===" | tee -a "$OUT_LOG"

  # Ensure idle before stopping
  local busy
  busy=$(curl -sf http://127.0.0.1:8080/slots | python3 -c 'import sys,json; print(int(any(s.get("is_processing") for s in json.load(sys.stdin))))' 2>/dev/null || echo 0)
  if [[ "$busy" != "0" ]]; then
    echo "ABORT: server busy before $cfg_name" | tee -a "$OUT_LOG"
    exit 2
  fi

  ./stop.sh muse-glimmer-llama-server >/dev/null 2>&1 || true

  # Wait briefly for GPU memory to clear before polling
  sleep 1
  local vfile="vram-${cfg_name}.tmp"
  local ffile="free-${cfg_name}.tmp"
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
  local wpid=$!

  local launch_args
  mapfile -t launch_args < <(python3 -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["launch"]))' "configs/${cfg_name}.json")
  if ! "${launch_args[@]}" >/dev/null 2>&1; then
    echo "LAUNCH_FAIL $cfg_name" | tee -a "$OUT_LOG"
    kill "$wpid" 2>/dev/null || true; wait "$wpid" 2>/dev/null || true
    rm -f "$vfile" "$ffile"
    return 0
  fi

  # Wait healthy
  local ok=0
  for _ in $(seq 1 120); do
    if curl -sf http://127.0.0.1:8080/v1/models >/dev/null 2>&1; then
      ok=1; break
    fi
    if [[ "$(docker inspect -f '{{.State.Running}}' muse-glimmer-llama-server 2>/dev/null || echo false)" != "true" ]]; then
      break
    fi
    sleep 0.5
  done

  if [[ "$ok" != "1" ]]; then
    echo "HEALTH_FAIL $cfg_name" | tee -a "$OUT_LOG"
    docker logs --tail 25 muse-glimmer-llama-server 2>&1 | tee -a "$OUT_LOG" || true
    kill "$wpid" 2>/dev/null || true; wait "$wpid" 2>/dev/null || true
    rm -f "$vfile" "$ffile"
    return 0
  fi

  local probe_out="ndraft-${tag}.json"
  python3 /home/sosiristseng/glimmer/opt/probe_ndraft.py http://127.0.0.1:8080 "$nd" "$probe_out" 384 2>&1 | tee -a "$OUT_LOG" || echo "PROBE_FAIL $cfg_name" | tee -a "$OUT_LOG"

  kill "$wpid" 2>/dev/null || true; wait "$wpid" 2>/dev/null || true
  local vpeak fmin
  vpeak=$(cat "$vfile" 2>/dev/null || echo 0)
  fmin=$(cat "$ffile" 2>/dev/null || echo 0)
  rm -f "$vfile" "$ffile"

  # Cross-check exact llama-server step_ms and mean_len from logs
  local logtmp="docker-${cfg_name}.tmp"
  docker logs muse-glimmer-llama-server >"$logtmp" 2>&1 || true
  python3 - "$logtmp" "$vpeak" "$fmin" <<'PY' | tee -a "$OUT_LOG"
import re, statistics, sys
log_path, vpeak, fmin = sys.argv[1], sys.argv[2], sys.argv[3]
txt = open(log_path, errors="replace").read()
tasks = {}
for line in txt.splitlines():
    m = re.search(r"id\s+(\d+)\s*\|\s*task\s+(\d+)\s*\|\s*eval time =\s*([\d.]+) ms /\s*(\d+) tokens.*?([\d.]+) tokens per second", line)
    if m:
        tasks.setdefault((int(m.group(1)), int(m.group(2))), {})["eval"] = (int(m.group(4)), float(m.group(3)), float(m.group(5)))
    m = re.search(r"id\s+(\d+)\s*\|\s*task\s+(\d+)\s*\|\s*draft acceptance =\s*([\d.]+)\s*\(\s*(\d+) accepted /\s*(\d+) generated\),\s*mean len =\s*([\d.]+)", line)
    if m:
        tasks.setdefault((int(m.group(1)), int(m.group(2))), {})["spec"] = (float(m.group(3)), int(m.group(4)), int(m.group(5)), float(m.group(6)))
full = [(k[1], v["eval"][0], v["eval"][1], v["eval"][2], v["spec"]) for k, v in sorted(tasks.items(), key=lambda kv: kv[0][1]) if "eval" in v and "spec" in v and v["eval"][0] >= 100]
c1, c2 = full[:6], full[6:]
def fmt(label, rows):
    if not rows: return f"{label}: none"
    tgs = [r[3] for r in rows]
    mls = [r[4][3] for r in rows]
    accs = [r[4][0] for r in rows]
    steps = [r[2] / (r[1] / r[4][3]) for r in rows]
    return f"{label}({len(rows)}): tg={statistics.median(tgs):.2f} step={statistics.median(steps):.2f}ms len={statistics.median(mls):.3f} acc={statistics.median(accs):.4f}"
print(f"  LOG {fmt('c1', c1)} | {fmt('c2', c2)} | peak={vpeak}MiB free={fmin}MiB")
PY
  rm -f "$logtmp"
  echo "=== DONE $cfg_name $(date +%H:%M:%S) ===" | tee -a "$OUT_LOG"
}

for spec in "$@"; do
  tag="${spec%%:*}"
  nd="${spec##*:}"
  run_one "$tag" "$nd"
done
echo "NDRAFT_SWEEP_COMPLETE" | tee -a "$OUT_LOG"
