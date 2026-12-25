#!/usr/bin/env python3
"""Concurrent full-context needle soak with continuous nvidia-smi free/used VRAM + anon RAM monitoring."""
import json, os, random, string, subprocess, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

WORDS = ("river stone paper cloud engine garden silver market winter orange signal harbor violet "
         "candle forest mirror thunder copper meadow lantern").split()

def make_doc(approx_tokens, seed, needles=3):
    rng = random.Random(seed)
    # Empirical ratio measured earlier: 380000 -> ~374700 tokens (~1.014x, so divide by 1.014 for ~exact)
    n_words = int(approx_tokens / 1.03)
    words = [rng.choice(WORDS) for _ in range(n_words)]
    codes = ["".join(rng.choices(string.ascii_uppercase + string.digits, k=8)) for _ in range(needles)]
    for i, c in enumerate(codes):
        pos = int(n_words * (i + 1) / (needles + 1))
        words.insert(pos, f". The secret code number {i + 1} is {c}. ")
    head = f"[doc {seed}-{time.time_ns()}] "
    q = "\n\nList every secret code number and its value that appears in the document above. Answer only with the codes."
    return head + " ".join(words) + q, codes

class Monitor(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.stop_ev = threading.Event()
        self.peak_used = 0
        self.min_free = 999999
        self.peak_anon = 0
    def run(self):
        cid = subprocess.run(["docker", "inspect", "-f", "{{.Id}}", "muse-glimmer-llama-server"],
                             capture_output=True, text=True).stdout.strip()
        cg = ""
        for p in [f"/sys/fs/cgroup/system.slice/docker-{cid}.scope", f"/sys/fs/cgroup/docker/{cid}"]:
            if os.path.isdir(p): cg = p; break
        while not self.stop_ev.wait(2.0):
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout.strip()
                u, f = [int(x.strip()) for x in out.split(",")]
                if u > self.peak_used: self.peak_used = u
                if f < self.min_free: self.min_free = f
            except Exception:
                pass
            if cg:
                try:
                    for line in open(f"{cg}/memory.stat"):
                        if line.startswith("anon "):
                            a = int(line.split()[1])
                            if a > self.peak_anon: self.peak_anon = a
                            break
                except Exception:
                    pass

def run_one(base, approx_tokens, seed):
    prompt, codes = make_doc(approx_tokens, seed)
    body = {
        "model": "muse-glimmer-1.5",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1024,
        "temperature": 0.0,
        "reasoning_effort": "low",
        "stream": False,
    }
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.loads(r.read())
    wall = time.monotonic() - t0
    msg = d["choices"][0]["message"]
    txt = (msg.get("content") or "") + "\n" + (msg.get("reasoning_content") or "")
    u, t = d.get("usage", {}), d.get("timings", {})
    found = sum(c in txt for c in codes)
    return {
        "seed": seed,
        "prompt_tokens": u.get("prompt_tokens"),
        "completion_tokens": u.get("completion_tokens"),
        "prompt_ms": round(t.get("prompt_ms", 0), 1),
        "prefill_tps": round(t.get("prompt_per_second", 0), 1),
        "decode_tps": round(t.get("predicted_per_second", 0), 2),
        "wall_s": round(wall, 2),
        "retrieval": f"{found}/{len(codes)}",
        "codes": codes,
        "answer_head": (msg.get("content") or "")[:200],
    }

if __name__ == "__main__":
    base = sys.argv[1]
    approx_tokens = int(sys.argv[2])
    n_conc = int(sys.argv[3])
    mon = Monitor(); mon.start()
    t0 = time.monotonic()
    with ThreadPoolExecutor(n_conc) as ex:
        rs = list(ex.map(lambda i: run_one(base, approx_tokens, seed=500 + i), range(n_conc)))
    wall = time.monotonic() - t0
    mon.stop_ev.set(); mon.join(timeout=5)
    out = {
        "approx_tokens": approx_tokens,
        "n_conc": n_conc,
        "total_prompt_tokens": sum(r["prompt_tokens"] or 0 for r in rs),
        "wall_s": round(wall, 2),
        "peak_vram_used_mib": mon.peak_used,
        "min_vram_free_mib": mon.min_free,
        "peak_anon_gib": round(mon.peak_anon / 2**30, 2),
        "results": rs,
    }
    print(json.dumps(out, indent=2), flush=True)
    ok = all(r["retrieval"] == "3/3" for r in rs) and mon.min_free >= 600
    sys.exit(0 if ok else 1)
