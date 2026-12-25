#!/usr/bin/env python3
"""Deterministic greedy (temp=0) c1 and c2 probe for speculative decoding N_DRAFT sweeps."""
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
    prompt_ms = float(t.get("prompt_ms", 0.0))
    pred_n = int(t.get("predicted_n", u.get("completion_tokens", 0)))
    tps = float(t.get("predicted_per_second", (pred_n / (pred_ms / 1000)) if pred_ms else 0.0))
    dn = int(t.get("draft_n", 0))
    da = int(t.get("draft_n_accepted", 0))
    return {
        "tokens": pred_n,
        "tps": round(tps, 2),
        "pred_ms": round(pred_ms, 1),
        "prompt_ms": round(prompt_ms, 1),
        "wall_s": round(dt, 3),
        "draft_n": dn,
        "draft_acc": da,
        "text": txt,
    }

def main():
    base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"
    n_draft = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    out_path = sys.argv[3] if len(sys.argv) > 3 else None
    max_tokens = int(sys.argv[4]) if len(sys.argv) > 4 else 384

    # Warm up graph / buffers (tiny request, discarded)
    call(base, "Say hi.", 16)

    # c1 sequential (6 prompts)
    c1 = []
    for i, p in enumerate(PROMPTS):
        r = call(base, p, max_tokens)
        r["prompt"] = i
        steps = r["draft_n"] / n_draft if n_draft > 0 else 0
        r["step_ms"] = round(r["pred_ms"] / steps, 2) if steps else 0.0
        r["mean_len"] = round(r["tokens"] / steps, 3) if steps else 0.0
        r["acc"] = round(r["draft_acc"] / r["draft_n"], 4) if r["draft_n"] else 0.0
        c1.append(r)

    # c2 concurrent (3 pairs using the same 6 prompts)
    c2_pairs = []
    c2_streams = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        for pair_idx in range(0, len(PROMPTS), 2):
            t0 = time.monotonic()
            f0 = ex.submit(call, base, PROMPTS[pair_idx], max_tokens)
            f1 = ex.submit(call, base, PROMPTS[pair_idx + 1], max_tokens)
            r0, r1 = f0.result(), f1.result()
            wall_s = time.monotonic() - t0
            for idx, r in ((pair_idx, r0), (pair_idx + 1, r1)):
                r["prompt"] = idx
                steps = r["draft_n"] / n_draft if n_draft > 0 else 0
                r["step_ms"] = round(r["pred_ms"] / steps, 2) if steps else 0.0
                r["mean_len"] = round(r["tokens"] / steps, 3) if steps else 0.0
                r["acc"] = round(r["draft_acc"] / r["draft_n"], 4) if r["draft_n"] else 0.0
                c2_streams.append(r)
            total_tok = r0["tokens"] + r1["tokens"]
            eval_agg = total_tok / (max(r0["pred_ms"], r1["pred_ms"]) / 1000.0)
            sum_tps = r0["tps"] + r1["tps"]
            wall_agg = total_tok / wall_s
            c2_pairs.append({
                "pair": [pair_idx, pair_idx + 1],
                "tokens": [r0["tokens"], r1["tokens"]],
                "eval_agg": round(eval_agg, 2),
                "sum_tps": round(sum_tps, 2),
                "wall_agg": round(wall_agg, 2),
                "wall_s": round(wall_s, 3),
            })

    summary = {
        "n_draft": n_draft,
        "max_tokens": max_tokens,
        "c1_tps_med": round(statistics.median(r["tps"] for r in c1), 2),
        "c1_step_ms_med": round(statistics.median(r["step_ms"] for r in c1), 2),
        "c1_mean_len_med": round(statistics.median(r["mean_len"] for r in c1), 3),
        "c1_acc_med": round(statistics.median(r["acc"] for r in c1), 4),
        "c1_tok_all": [r["tokens"] for r in c1],
        "c1_tps_all": [r["tps"] for r in c1],
        "c2_eval_agg_med": round(statistics.median(p["eval_agg"] for p in c2_pairs), 2),
        "c2_sum_tps_med": round(statistics.median(p["sum_tps"] for p in c2_pairs), 2),
        "c2_wall_agg_med": round(statistics.median(p["wall_agg"] for p in c2_pairs), 2),
        "c2_step_ms_med": round(statistics.median(r["step_ms"] for r in c2_streams), 2),
        "c2_mean_len_med": round(statistics.median(r["mean_len"] for r in c2_streams), 3),
        "c2_acc_med": round(statistics.median(r["acc"] for r in c2_streams), 4),
        "c2_eval_agg_all": [p["eval_agg"] for p in c2_pairs],
        "c2_sum_tps_all": [p["sum_tps"] for p in c2_pairs],
        "c2_step_ms_all": [r["step_ms"] for r in c2_streams],
        "c1": c1,
        "c2_pairs": c2_pairs,
        "c2_streams": c2_streams,
    }
    print(
        f"ND={n_draft:2d} | "
        f"c1={summary['c1_tps_med']:6.2f} tok/s (step={summary['c1_step_ms_med']:5.2f}ms len={summary['c1_mean_len_med']:.3f} acc={summary['c1_acc_med']:.4f}) | "
        f"c2_eval={summary['c2_eval_agg_med']:6.2f} c2_sum={summary['c2_sum_tps_med']:6.2f} c2_wall={summary['c2_wall_agg_med']:6.2f} "
        f"(step={summary['c2_step_ms_med']:5.2f}ms len={summary['c2_mean_len_med']:.3f} acc={summary['c2_acc_med']:.4f})"
    )
    if out_path:
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)

if __name__ == "__main__":
    main()
