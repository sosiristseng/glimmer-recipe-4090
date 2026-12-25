#!/usr/bin/env bash
set -euo pipefail
cd /home/sosiristseng/glimmer/opt
LOCK=${QUEUE_LOCK:-/tmp/inference-hillclimb.lock}
exec 9>"$LOCK"; flock 9
echo "=== BENCH 576K $(date +%H:%M:%S) ==="
python3 /home/sosiristseng/glimmer/.agents/skills/inference-optimisation/scripts/bench.py run configs/iq4xs-nouni-576k-b512-ub512.json > runs-iq4xs-nouni-576k-b512-ub512.log 2>&1
python3 /home/sosiristseng/glimmer/opt/parse_timings.py muse-glimmer-llama-server 5m
echo "=== SOAK 576K c2 (~575K x 2 = ~1.15M live) $(date +%H:%M:%S) ==="
python3 /home/sosiristseng/glimmer/opt/soak_nouni.py http://127.0.0.1:8080 578000 2
echo "SOAK_576K_COMPLETE $(date +%H:%M:%S)"
