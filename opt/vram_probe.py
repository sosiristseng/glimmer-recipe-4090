#!/usr/bin/env python3
"""Quickly launch each config with -lv 4 (optional), verify healthy, log VRAM & slot n_ctx & memory breakdown."""
import json, subprocess, sys, time, urllib.request

def wait_healthy(timeout=90):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        try:
            with urllib.request.urlopen("http://127.0.0.1:8080/v1/models", timeout=3) as r:
                if json.loads(r.read()).get("data"):
                    return time.monotonic() - t0
        except Exception:
            pass
        # check container still alive
        st = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", "muse-glimmer-llama-server"],
                            capture_output=True, text=True).stdout.strip()
        if st != "true":
            return None
        time.sleep(0.5)
    return None

def get_vram():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip()
    u, f = [int(x.strip()) for x in out.split(",")]
    return u, f

def get_proc_vram():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip()
    return sum(int(l.split(",")[1].strip()) for l in out.splitlines() if l.strip())

def get_slots():
    try:
        with urllib.request.urlopen("http://127.0.0.1:8080/slots", timeout=5) as r:
            s = json.load(r)
            return [(x["id"], x["n_ctx"]) for x in s]
    except Exception as e:
        return str(e)

def is_idle():
    try:
        with urllib.request.urlopen("http://127.0.0.1:8080/slots", timeout=3) as r:
            return not any(x.get("is_processing") for x in json.load(r))
    except Exception:
        return True

verbose = "--lv4" in sys.argv
names = [a for a in sys.argv[1:] if not a.startswith("--")]

for name in names:
    cfg = json.load(open(f"/home/sosiristseng/glimmer/opt/configs/{name}.json"))
    if not is_idle():
        print(f"ABORT: server busy before {name}", flush=True)
        sys.exit(2)
    subprocess.run(cfg["stop"], capture_output=True)
    cmd = list(cfg["launch"])
    if verbose:
        cmd.extend(["-lv", "4"])
    subprocess.run(cmd, check=True, capture_output=True)
    dt = wait_healthy(90)
    if dt is None:
        logs = subprocess.run(["docker", "logs", "--tail", "30", "muse-glimmer-llama-server"],
                              capture_output=True, text=True)
        print(f"FAIL {name}: exited or unhealthy", flush=True)
        for line in (logs.stdout + logs.stderr).splitlines()[-20:]:
            if any(k in line.lower() for k in ("err", "oom", "fail", "alloc", "mem", "ctx", "unified", "cuda", "assert")):
                print("  ", line, flush=True)
        continue
    u, f = get_vram()
    pv = get_proc_vram()
    slots = get_slots()
    logs = subprocess.run(["docker", "logs", "muse-glimmer-llama-server"],
                          capture_output=True, text=True)
    txt = logs.stdout + logs.stderr
    info_lines = [l for l in txt.splitlines() if any(k in l for k in (
        "kv_unified", "capping per-slot", "KV buffer size", "compute buffer size",
        "output buffer size", "CUDA0 model buffer size", "n_ctx_slot", "prompt sharing",
        "DFlash", "alloc_params", "llama_memory_breakdown", "MiB ="
    ))]
    print(f"OK {name}: startup={dt:.1f}s used={u}MiB free={f}MiB proc={pv}MiB slots={slots}", flush=True)
    for l in info_lines[:20]:
        print("  ", l.strip(), flush=True)
