#!/usr/bin/env python3
"""Run 3 concurrent decode tasks (short + long prefill) with 0.5s nvidia-smi VRAM monitoring."""
import concurrent.futures
import json
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

SHORT_PROMPTS = [
    "Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests.",
    "Explain, step by step, how TCP congestion control works, including slow start and fast recovery.",
    "Compare B-trees and LSM-trees for a write-heavy database workload. Use a table and give a recommendation.",
]

def make_long_prompt(idx, approx_words=12000):
    # Deterministic varied filler text so slots don't share identical prefixes
    base = (
        f"Document section {idx} discusses distributed consensus, log replication, write-ahead logs, "
        "buffer pool eviction policies, NVMe queue depths, cache locality, and vectorized execution. "
    )
    reps = max(1, approx_words // len(base.split()))
    filler = " ".join(f"[{idx}:{i}] {base}" for i in range(reps))
    return (
        f"Read the following technical note carefully (marker ALPHA-{idx}-9472).\n\n"
        f"{filler}\n\n"
        f"What was the exact marker code at the start of the note? Then summarize the topics in 200 words."
    )

def call(base, prompt, max_tokens):
    body = {
        "model": "muse-glimmer-1.5",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
        "cache_prompt": False,
    }
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read())
    dt = time.monotonic() - t0
    msg = d["choices"][0]["message"]
    txt = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
    u = d.get("usage", {})
    t = d.get("timings", {})
    return {
        "prompt_tokens": int(t.get("prompt_n", u.get("prompt_tokens", 0))),
        "prompt_ms": round(float(t.get("prompt_ms", 0.0)), 1),
        "prompt_tps": round(float(t.get("prompt_per_second", 0.0)), 1),
        "tokens": int(t.get("predicted_n", u.get("completion_tokens", 0))),
        "pred_ms": round(float(t.get("predicted_ms", dt * 1000)), 1),
        "tps": round(float(t.get("predicted_per_second", 0.0)), 2),
        "draft_n": int(t.get("draft_n", 0)),
        "draft_acc": int(t.get("draft_n_accepted", 0)),
        "wall_s": round(dt, 2),
        "text_head": txt[:200],
        "text_full_len": len(txt),
        "text": txt,
        "has_marker": None,
    }

class VramMonitor:
    def __init__(self, interval=0.5):
        self.interval = interval
        self.stop_evt = threading.Event()
        self.peak_used = 0
        self.min_free = 999999
        self.samples = 0
        self.t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop_evt.is_set():
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
                capture_output=True, text=True
            ).stdout.strip().splitlines()
            if out:
                u, f = [int(x.strip()) for x in out[0].split(",")]
                if u > self.peak_used: self.peak_used = u
                if f < self.min_free: self.min_free = f
                self.samples += 1
            self.stop_evt.wait(self.interval)

    def start(self): self.t.start()
    def stop(self):
        self.stop_evt.set()
        self.t.join(timeout=2)

def run_batch(base, prompts, max_tokens, n_draft, label):
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as ex:
        futs = [ex.submit(call, base, p, max_tokens) for p in prompts]
        res = [f.result() for f in futs]
    wall_s = time.monotonic() - t0
    tot_tok = sum(r["tokens"] for r in res)
    max_pred_ms = max(r["pred_ms"] for r in res)
    eval_agg = tot_tok / (max_pred_ms / 1000.0) if max_pred_ms else 0.0
    sum_tps = sum(r["tps"] for r in res)
    steps_list = [r["pred_ms"] / (r["draft_n"] / n_draft) for r in res if r["draft_n"] > 0]
    lens_list = [r["tokens"] / (r["draft_n"] / n_draft) for r in res if r["draft_n"] > 0]
    accs_list = [r["draft_acc"] / r["draft_n"] for r in res if r["draft_n"] > 0]
    print(
        f"  [{label}] n={len(res)} wall={wall_s:.2f}s | "
        f"ptok={[r['prompt_tokens'] for r in res]} pp={[r['prompt_tps'] for r in res]} | "
        f"ctok={[r['tokens'] for r in res]} tps={[r['tps'] for r in res]} | "
        f"eval_agg={eval_agg:.2f} sum_tps={sum_tps:.2f} "
        f"step_med={statistics.median(steps_list):.2f}ms len_med={statistics.median(lens_list):.3f} acc_med={statistics.median(accs_list):.4f}",
        flush=True,
    )
    return {"label": label, "wall_s": round(wall_s, 2), "eval_agg": round(eval_agg, 2), "sum_tps": round(sum_tps, 2), "streams": res}

def main():
    base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"
    n_draft = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    out_path = sys.argv[3] if len(sys.argv) > 3 else None

    mon = VramMonitor(0.5)
    mon.start()
    try:
        # Warmup
        call(base, "Say hi.", 16)
        # Check idle VRAM before heavy batch
        idle_before = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader"],
            capture_output=True, text=True
        ).stdout.strip()
        short_res = run_batch(base, SHORT_PROMPTS, 384, n_draft, "c3_short")
        long_prompts = [make_long_prompt(i, approx_words=6000) for i in range(3)]
        long_res = run_batch(base, long_prompts, 384, n_draft, "c3_long")
        for i, r in enumerate(long_res["streams"]):
            r["has_marker"] = (f"ALPHA-{i}-9472" in r.pop("text", ""))
        for r in short_res["streams"]:
            r.pop("text", None)
        idle_after = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader"],
            capture_output=True, text=True
        ).stdout.strip()
    finally:
        mon.stop()

    print(
        f"  VRAM: before={idle_before} | after={idle_after} | "
        f"peak_used={mon.peak_used} MiB | min_free={mon.min_free} MiB ({mon.samples} samples) | "
        f"markers={[r['has_marker'] for r in long_res['streams']]} | "
        f"{'PASS >500MiB' if mon.min_free > 500 else 'FAIL <=500MiB'}",
        flush=True,
    )
    if out_path:
        json.dump({
            "idle_before": idle_before,
            "idle_after": idle_after,
            "peak_used_mib": mon.peak_used,
            "min_free_mib": mon.min_free,
            "samples": mon.samples,
            "short": short_res,
            "long": long_res,
        }, open(out_path, "w"), indent=2)

if __name__ == "__main__":
    main()
