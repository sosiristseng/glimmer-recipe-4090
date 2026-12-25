#!/usr/bin/env python3
"""Config generator derived from BASE_ARGS (UD-Q4_K_XL + dflash-Q4_K_M + q8_0 KV, SLOTS=2, 746496 pool)."""
import json

BASE_ARGS = [
    "--model", "/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",
    "--spec-draft-model", "/models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
    "--spec-type", "draft-dflash",
    "--mmproj", "/models/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
    "--no-mmproj-offload",
    "--spec-draft-n-max", "15",
    "-ngld", "999",
    "-ngl", "999",
    "-fa", "on",
    "-c", "746496",
    "--fit", "off",
    "-b", "2048",
    "-ub", "512",
    "--jinja",
    "--parallel", "2",
    "--kv-unified",
    "--kv-unified-per-slot", "393216",
    "--cache-type-k", "q8_0",
    "--cache-type-v", "q8_0",
    "--spec-draft-type-k", "q8_0",
    "--spec-draft-type-v", "q8_0",
    "--temp", "1.0",
    "--top-p", "0.95",
    "--top-k", "64",
    "--host", "0.0.0.0",
    "--port", "8080",
    "--alias", "muse-glimmer-1.5",
]

def replace_flag(args, flag, value):
    out = list(args)
    if flag in out:
        i = out.index(flag); out[i + 1] = str(value)
    else:
        out.extend([flag, str(value)])
    return out

def remove_flag(args, flag, has_val=False):
    out = list(args)
    while flag in out:
        i = out.index(flag)
        del out[i:i+(2 if has_val else 1)]
    return out

def make_cfg(name, args, env=None, concurrency=2, prefill_lengths=(4096, 32768), temperature=0.6):
    launch = ["/home/sosiristseng/glimmer/opt/launch.sh"]
    if env:
        for k, v in env.items():
            launch.extend(["--env", f"{k}={v}"])
        launch.append("--")
    launch.extend(args)
    return {
        "name": name,
        "base_url": "http://127.0.0.1:8080",
        "model": "muse-glimmer-1.5",
        "launch": launch,
        "stop": ["/home/sosiristseng/glimmer/opt/stop.sh", "muse-glimmer-llama-server"],
        "health_timeout_s": 300,
        "concurrency": concurrency,
        "prefill_lengths": list(prefill_lengths),
        "temperature": temperature,
        "extra_body": {"top_p": 0.95, "top_k": 64},
        "memory": {
            "cap_gib": 46,
            "probe": [
                "bash",
                "/home/sosiristseng/glimmer/.agents/skills/inference-optimisation/scripts/mem.sh",
                "muse-glimmer-llama-server",
            ],
            "interval_s": 3,
        },
        "require_ac": True,
        "server_args": list(args),
        "env": env or {},
    }
