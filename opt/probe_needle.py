#!/usr/bin/env python3
"""Long-context needle retrieval and concurrent full-length soak tester."""
import json, random, string, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

WORDS = ("river stone paper cloud engine garden silver market winter orange signal harbor violet "
         "candle forest mirror thunder copper meadow lantern").split()

def make_doc(approx_tokens, seed, needles=3):
    rng = random.Random(seed)
    n_words = int(approx_tokens / 1.057)
    words = [rng.choice(WORDS) for _ in range(n_words)]
    codes = ["".join(rng.choices(string.ascii_uppercase + string.digits, k=8)) for _ in range(needles)]
    for i, c in enumerate(codes):
        pos = int(n_words * (i + 1) / (needles + 1))
        words.insert(pos, f". The secret code number {i + 1} is {c}. ")
    head = f"[doc {seed}-{time.time_ns()}] "
    q = "\n\nList every secret code number and its value that appears in the document above. Answer only with the codes."
    return head + " ".join(words) + q, codes

def run_one(base, approx_tokens, seed, max_tokens=256):
    prompt, codes = make_doc(approx_tokens, seed)
    body = {"model": "muse-glimmer-1.5", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0.0, "stream": False}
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
    return {"seed": seed, "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
            "prompt_ms": round(t.get("prompt_ms", 0), 1), "prefill_tps": round(t.get("prompt_per_second", 0), 1),
            "decode_tps": round(t.get("predicted_per_second", 0), 2), "wall_s": round(wall, 2),
            "retrieval": f"{found}/{len(codes)}", "codes": codes, "answer_head": (msg.get("content") or "")[:200]}

if __name__ == "__main__":
    base, approx_tokens = sys.argv[1], int(sys.argv[2])
    n_conc = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    with ThreadPoolExecutor(n_conc) as ex:
        rs = list(ex.map(lambda i: run_one(base, approx_tokens, seed=200 + i), range(n_conc)))
    print(json.dumps(rs, indent=2))
    sys.exit(0 if all(r["retrieval"] == "3/3" for r in rs) else 1)
