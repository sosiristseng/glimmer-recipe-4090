#!/usr/bin/env python3
"""Deterministic greedy (temp=0) c1, c2, and c3 probe for N_DRAFT sweeps on SLOTS=3."""
import concurrent.futures
import json
import statistics
import sys
import time
import urllib.request

PROMPTS = [
    "Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests.",
    "Explain, step by step, how TCP congestion control works, including slow start and fast recovery.",
    "Write a short story (about 600 words) about a lighthouse keeper who finds a message in a bottle.",
    "Compare B-trees and LSM-trees for a write-heavy database workload. Use a table and give a recommendation.",
    "Write a bash script that backs up a directory to a timestamped tar.gz and keeps only the last 7 backups.",
    "Summarise the causes and consequences of the 1929 stock market crash in five paragraphs.",
]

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
    pred_ms = float(t.get("predicted_ms", dt * 1000))
    pred_n = int(t.get("predicted_n", u.get("completion_tokens", 0)))
    tps = float(t.get("predicted_per_second", (pred_n / (pred_ms / 1000)) if pred_ms else 0.0))
    dn = int(t.get("draft_n", 0))
    da = int(t.get("draft_n_accepted", 0))
    return {
        "tokens": pred_n,
        "tps": round(tps, 2),
        "pred_ms": round(pred_ms, 1),
        "wall_s": round(dt, 3),
        "draft_n": dn,
        "draft_acc": da,
        "text": txt,
    }

def enrich(r, idx, n_draft):
    r["prompt"] = idx
    steps = r["draft_n"] / n_draft if n_draft > 0 else 0
    r["step_ms"] = round(r["pred_ms"] / steps, 2) if steps else 0.0
    r["mean_len"] = round(r["tokens"] / steps, 3) if steps else 0.0
    r["acc"] = round(r["draft_acc"] / r["draft_n"], 4) if r["draft_n"] else 0.0
    return r

def run_grouped(base, groups, max_tokens, n_draft):
    all_streams = []
    agg_list = []
    sum_list = []
    wall_agg_list = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(len(g) for g in groups)) as ex:
        for g in groups:
            t0 = time.monotonic()
            futs = [(idx, ex.submit(call, base, PROMPTS[idx], max_tokens)) for idx in g]
            rs = [enrich(f.result(), idx, n_draft) for idx, f in futs]
            wall_s = time.monotonic() - t0
            all_streams.extend(rs)
            tot_tok = sum(r["tokens"] for r in rs)
            max_pred_ms = max(r["pred_ms"] for r in rs)
            agg_list.append(round(tot_tok / (max_pred_ms / 1000.0), 2) if max_pred_ms else 0.0)
            sum_list.append(round(sum(r["tps"] for r in rs), 2))
            wall_agg_list.append(round(tot_tok / wall_s, 2))
    return all_streams, agg_list, sum_list, wall_agg_list

def main():
    base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"
    n_draft = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    out_path = sys.argv[3] if len(sys.argv) > 3 else None
    max_tokens = int(sys.argv[4]) if len(sys.argv) > 4 else 384

    # Warmup
    call(base, "Say hi.", 16)

    c1 = [enrich(call(base, p, max_tokens), i, n_draft) for i, p in enumerate(PROMPTS)]
    c2_s, c2_eval, c2_sum, c2_wall = run_grouped(base, [(0, 1), (2, 3), (4, 5)], max_tokens, n_draft)
    c3_s, c3_eval, c3_sum, c3_wall = run_grouped(base, [(0, 1, 2), (3, 4, 5)], max_tokens, n_draft)

    summary = {
        "n_draft": n_draft,
        "max_tokens": max_tokens,
        "c1_tps_med": round(statistics.median(r["tps"] for r in c1), 2),
        "c1_step_ms_med": round(statistics.median(r["step_ms"] for r in c1), 2),
        "c1_mean_len_med": round(statistics.median(r["mean_len"] for r in c1), 3),
        "c1_acc_med": round(statistics.median(r["acc"] for r in c1), 4),
        "c2_eval_med": round(statistics.median(c2_eval), 2),
        "c2_sum_med": round(statistics.median(c2_sum), 2),
        "c2_wall_med": round(statistics.median(c2_wall), 2),
        "c2_step_ms_med": round(statistics.median(r["step_ms"] for r in c2_s), 2),
        "c2_mean_len_med": round(statistics.median(r["mean_len"] for r in c2_s), 3),
        "c2_acc_med": round(statistics.median(r["acc"] for r in c2_s), 4),
        "c2_eval_all": c2_eval,
        "c3_eval_med": round(statistics.median(c3_eval), 2),
        "c3_sum_med": round(statistics.median(c3_sum), 2),
        "c3_wall_med": round(statistics.median(c3_wall), 2),
        "c3_step_ms_med": round(statistics.median(r["step_ms"] for r in c3_s), 2),
        "c3_mean_len_med": round(statistics.median(r["mean_len"] for r in c3_s), 3),
        "c3_acc_med": round(statistics.median(r["acc"] for r in c3_s), 4),
        "c3_eval_all": c3_eval,
        "c3_sum_all": c3_sum,
        "c3_wall_all": c3_wall,
        "c3_step_all": [r["step_ms"] for r in c3_s],
        "c1": c1,
        "c2_streams": c2_s,
        "c3_streams": c3_s,
    }
    print(
        f"ND={n_draft:2d} | "
        f"c1={summary['c1_tps_med']:6.2f} ({summary['c1_step_ms_med']:5.2f}ms len={summary['c1_mean_len_med']:.3f}) | "
        f"c2={summary['c2_eval_med']:6.2f} sum={summary['c2_sum_med']:6.2f} ({summary['c2_step_ms_med']:5.2f}ms len={summary['c2_mean_len_med']:.3f}) | "
        f"c3={summary['c3_eval_med']:6.2f} sum={summary['c3_sum_med']:6.2f} ({summary['c3_step_ms_med']:5.2f}ms len={summary['c3_mean_len_med']:.3f})"
    )
    if out_path:
        # keep text only for c1 to keep files small
        for r in summary["c2_streams"] + summary["c3_streams"]:
            r.pop("text", None)
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)

if __name__ == "__main__":
    main()
