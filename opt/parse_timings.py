#!/usr/bin/env python3
"""Parse llama-server slot timing, draft acceptance, exact step_time_ms, and VRAM from docker logs."""
import re, statistics, subprocess, sys

container = sys.argv[1] if len(sys.argv) > 1 else "muse-glimmer-llama-server"
since = sys.argv[2] if len(sys.argv) > 2 else "10m"
out = subprocess.run(["docker", "logs", "--since", since, container], capture_output=True, text=True)
txt = out.stdout + "\n" + out.stderr

tasks, prompts, graphs, reallocs = {}, [], [], []
for line in txt.splitlines():
    m = re.search(r"id\s+(\d+)\s*\|\s*task\s+(\d+)\s*\|\s*prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens.*?([\d.]+) tokens per second", line)
    if m:
        prompts.append((int(m.group(4)), float(m.group(3)), float(m.group(5))))
    m = re.search(r"id\s+(\d+)\s*\|\s*task\s+(\d+)\s*\|\s*eval time =\s*([\d.]+) ms /\s*(\d+) tokens.*?([\d.]+) tokens per second", line)
    if m:
        tasks.setdefault((int(m.group(1)), int(m.group(2))), {})["eval"] = (int(m.group(4)), float(m.group(3)), float(m.group(5)))
    m = re.search(r"id\s+(\d+)\s*\|\s*task\s+(\d+)\s*\|\s*draft acceptance =\s*([\d.]+)\s*\(\s*(\d+) accepted /\s*(\d+) generated\),\s*mean len =\s*([\d.]+)", line)
    if m:
        tasks.setdefault((int(m.group(1)), int(m.group(2))), {})["spec"] = (float(m.group(3)), int(m.group(4)), int(m.group(5)), float(m.group(6)))
    m = re.search(r"graphs reused =\s*(\d+)", line)
    if m:
        graphs.append(int(m.group(1)))
    m = re.search(r"graph reallocs =\s*(\d+)\s*/\s*(\d+)", line)
    if m:
        reallocs.append((int(m.group(1)), int(m.group(2))))

full = [(k[1], v["eval"][0], v["eval"][1], v["eval"][2], v.get("spec")) for k, v in sorted(tasks.items(), key=lambda kv: kv[0][1]) if "eval" in v and v["eval"][0] >= 100]
c1 = full[:6]
c2 = full[6:]
def summarize(label, rows):
    if not rows: return
    tgs = [r[3] for r in rows]
    steps = [r[2] / (r[1] / r[4][3]) for r in rows if r[4]]
    mls = [r[4][3] for r in rows if r[4]]
    accs = [r[4][0] for r in rows if r[4]]
    if steps:
        print(f"  {label} ({len(rows)}): tg_med={statistics.median(tgs):.2f}, step_ms_med={statistics.median(steps):.2f} {[round(s,2) for s in steps]}, mean_len_med={statistics.median(mls):.2f} {[round(x,2) for x in mls]}, acc_med={statistics.median(accs):.4f}")
    else:
        print(f"  {label} ({len(rows)}): tg_med={statistics.median(tgs):.2f} (no spec)")
summarize("c1", c1)
summarize("c2", c2)
big = [p for p in prompts if p[0] >= 1000]
if big:
    print(f"  prompts (>=1K): {[(p[0], round(p[1],1), round(p[2],1)) for p in big]}")
if graphs:
    print(f"  graphs reused max={max(graphs)}, reallocs last={reallocs[-1] if reallocs else None}")
vram = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
print(f"  nvidia-smi used/free: {vram}")
