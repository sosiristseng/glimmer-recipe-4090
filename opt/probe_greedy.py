#!/usr/bin/env python3
"""Deterministic greedy (temp=0) probe for speculative decoding step_ms vs mean_len and greedy equivalence."""
import json, statistics, sys, time, urllib.request

PROMPTS = [
    "Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests.",
    "Explain, step by step, how TCP congestion control works, including slow start and fast recovery.",
    "Write a short story (about 600 words) about a lighthouse keeper who finds a message in a bottle.",
    "Compare B-trees and LSM-trees for a write-heavy database workload. Use a table and give a recommendation.",
    "Write a bash script that backs up a directory to a timestamped tar.gz and keeps only the last 7 backups.",
    "Summarise the causes and consequences of the 1929 stock market crash in five paragraphs.",
]

base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"
out_path = sys.argv[2] if len(sys.argv) > 2 else None
max_tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 384

results = []
for i, p in enumerate(PROMPTS):
    body = {
        "model": "muse-glimmer-1.5",
        "messages": [{"role": "user", "content": p}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read())
    dt = time.monotonic() - t0
    msg = d["choices"][0]["message"]
    txt = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
    u = d.get("usage", {})
    t = d.get("timings", {})
    pred_ms = t.get("predicted_ms", dt * 1000)
    pred_n = t.get("predicted_n", u.get("completion_tokens", 0))
    tps = t.get("predicted_per_second", (pred_n / (pred_ms / 1000)) if pred_ms else 0)
    dn = t.get("draft_n", 0)
    da = t.get("draft_n_accepted", 0)
    results.append({"prompt": i, "tokens": pred_n, "tps": round(tps, 2), "pred_ms": round(pred_ms, 1),
                    "draft_n": dn, "draft_acc": da, "text": txt})
    print(f"  gp{i}: {pred_n} tok, {tps:.2f} tok/s, draft {da}/{dn}", flush=True)

med_tps = statistics.median(r["tps"] for r in results)
print(f"  GREEDY_MEDIAN: {med_tps:.2f} tok/s")
if out_path:
    json.dump({"median_tps": med_tps, "results": results}, open(out_path, "w"), indent=2)
