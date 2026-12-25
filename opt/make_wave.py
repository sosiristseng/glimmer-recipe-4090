#!/usr/bin/env python3
"""Generate single-change A/B configs derived from the current best base args."""
import json, os, sys
sys.path.insert(0, "/home/sosiristseng/glimmer/opt")
from gen_cfg import BASE_ARGS, replace_flag, remove_flag, make_cfg

OUT = "/home/sosiristseng/glimmer/opt/configs"

def write_cfg(name, args, env=None):
    cfg = make_cfg(name, args, env=env)
    with open(os.path.join(OUT, f"{name}.json"), "w") as f:
        json.dump(cfg, f, indent=2)

if __name__ == "__main__":
    nmax = sys.argv[1] if len(sys.argv) > 1 else "5"
    bs = "--bs" in sys.argv
    base = replace_flag(BASE_ARGS, "--spec-draft-n-max", nmax)
    if bs:
        base.append("--backend-sampling")
    tag = f"b{nmax}" + ("bs" if bs else "")

    # Controls
    for i in range(1, 10):
        write_cfg(f"{tag}-ctl-{i}", base)

    # Backend sampling toggle
    if not bs:
        write_cfg(f"{tag}-bs", base + ["--backend-sampling"])
    else:
        write_cfg(f"{tag}-nobs", remove_flag(base, "--backend-sampling"))
    write_cfg(f"{tag}-draft-nobs", base + ["--no-spec-draft-backend-sampling"])
    write_cfg(f"{tag}-draft-prob", base + ["--spec-draft-sampling", "probabilistic"])
    write_cfg(f"{tag}-pmin05", base + ["--spec-draft-p-min", "0.05"])
    write_cfg(f"{tag}-pmin10", base + ["--spec-draft-p-min", "0.10"])
    write_cfg(f"{tag}-nmin1", base + ["--spec-draft-n-min", "1"])

    # CUDA env vars (one at a time)
    for k, ek, ev in [
        ("graph-opt", "GGML_CUDA_GRAPH_OPT", "1"),
        ("pdl", "GGML_CUDA_PDL", "1"),
        ("mmq-q4", "GGML_CUDA_MMQ_PREC", "q4"),
        ("mmq-q8", "GGML_CUDA_MMQ_PREC", "q8"),
        ("cublas-f16", "GGML_CUDA_CUBLAS_COMPUTE_TYPE", "f16"),
        ("cache-ovl", "GGML_CUDA_CACHE_OVERLAP", "1"),
        ("reg-host", "GGML_CUDA_REGISTER_HOST", "1"),
        ("conv-scr", "GGML_CUDA_CONVERT_SCRATCH", "1"),
        ("share-cbuf", "LLAMA_SHARE_COMPUTE_BUFFERS", "1"),
        ("no-fusion", "GGML_CUDA_DISABLE_FUSION", "1"),
    ]:
        write_cfg(f"{tag}-{k}", base, env={ek: ev})

    # Threading / polling / priority
    write_cfg(f"{tag}-poll0", base + ["--poll", "0"])
    write_cfg(f"{tag}-poll100", base + ["--poll", "100"])
    write_cfg(f"{tag}-prio2", base + ["--prio", "2", "--prio-batch", "2"])
    write_cfg(f"{tag}-t4", base + ["-t", "4"])
    write_cfg(f"{tag}-t16", base + ["-t", "16"])
    write_cfg(f"{tag}-tb24", base + ["-tb", "24"])

    # Batch / ubatch / draft-ubatch / ctx-pool
    write_cfg(f"{tag}-b4096", replace_flag(base, "-b", "4096"))
    write_cfg(f"{tag}-ub256", replace_flag(base, "-ub", "256"))
    write_cfg(f"{tag}-ub1024", replace_flag(base, "-ub", "1024"))
    write_cfg(f"{tag}-dub64", base + ["--spec-draft-n-ubatch", "64"])
    write_cfg(f"{tag}-dub128", base + ["--spec-draft-n-ubatch", "128"])
    write_cfg(f"{tag}-dub64-ub1024", replace_flag(base + ["--spec-draft-n-ubatch", "64"], "-ub", "1024"))
    write_cfg(f"{tag}-c786k", replace_flag(base, "-c", "786432"))

    # KV cache dtypes (746K and true 786K = 2 x 393,216)
    for kname, ctk, ctv in [
        ("kv-f8", "f8_e4m3", "f8_e4m3"),
        ("kv-k8v4", "q8_0", "q4_0"),
        ("kv-k8viq4", "q8_0", "iq4_nl"),
        ("kv-q40", "q4_0", "q4_0"),
        ("kv-iq4nl", "iq4_nl", "iq4_nl"),
    ]:
        a = replace_flag(replace_flag(base, "--cache-type-k", ctk), "--cache-type-v", ctv)
        write_cfg(f"{tag}-{kname}", a)
        write_cfg(f"{tag}-{kname}-786k", replace_flag(a, "-c", "786432"))
        write_cfg(f"{tag}-{kname}-786k-ub1024", replace_flag(replace_flag(a, "-c", "786432"), "-ub", "1024"))
        write_cfg(f"{tag}-{kname}-786k-ub2048", replace_flag(replace_flag(a, "-c", "786432"), "-ub", "2048"))

    # Draft KV f16 / q4_0
    write_cfg(f"{tag}-dkv-f16", replace_flag(replace_flag(base, "--spec-draft-type-k", "f16"), "--spec-draft-type-v", "f16"))
    write_cfg(f"{tag}-dkv-q40", replace_flag(replace_flag(base, "--spec-draft-type-k", "q4_0"), "--spec-draft-type-v", "q4_0"))

    # Models & draft variants (labelled trades)
    write_cfg(f"{tag}-draft-q4k", replace_flag(base, "--spec-draft-model", "/models/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf"))
    write_cfg(f"{tag}-iq4xs", replace_flag(base, "--model", "/models/Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf"))

    # IQ3_S variants (lossy quant trade; token_embd is 2.69 GB BF16!)
    iq3 = replace_flag(base, "--model", "/models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf")
    write_cfg(f"{tag}-iq3s", iq3)
    write_cfg(f"{tag}-iq3s-786k", replace_flag(iq3, "-c", "786432"))
    write_cfg(f"{tag}-iq3s-embdcpu-786k", replace_flag(iq3, "-c", "786432") + ["-ot", r"token_embd\.weight=CPU"])
    write_cfg(f"{tag}-iq3s-embdcpu-786k-ub1024", replace_flag(replace_flag(iq3, "-c", "786432"), "-ub", "1024") + ["-ot", r"token_embd\.weight=CPU"])
    write_cfg(f"{tag}-iq3s-embdcpu-786k-ub2048", replace_flag(replace_flag(iq3, "-c", "786432"), "-ub", "2048") + ["-ot", r"token_embd\.weight=CPU"])
    write_cfg(f"{tag}-iq3s-q40-786k-ub2048", replace_flag(replace_flag(replace_flag(replace_flag(iq3, "--cache-type-k", "q4_0"), "--cache-type-v", "q4_0"), "-c", "786432"), "-ub", "2048"))
    write_cfg(f"{tag}-iq3s-q40-embdcpu-786k-ub2048", replace_flag(replace_flag(replace_flag(replace_flag(iq3, "--cache-type-k", "q4_0"), "--cache-type-v", "q4_0"), "-c", "786432"), "-ub", "2048") + ["-ot", r"token_embd\.weight=CPU"])

    # Embedding offload test on UD-Q4_K_XL
    write_cfg(f"{tag}-embdcpu", base + ["-ot", r"token_embd\.weight=CPU"])
    write_cfg(f"{tag}-embdcpu-786k", replace_flag(base, "-c", "786432") + ["-ot", r"token_embd\.weight=CPU"])
    write_cfg(f"{tag}-embdcpu-786k-ub1024", replace_flag(replace_flag(base, "-c", "786432"), "-ub", "1024") + ["-ot", r"token_embd\.weight=CPU"])

    print(f"Generated wave configs with base tag={tag}")
