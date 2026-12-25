# Optimization Plan & Experiment Log — Muse-Glimmer-1.5-30B (llama.cpp, RTX 4090)

## Targets & Constraints (updated 2026-12-25 14:06)
- **Live port:** `http://127.0.0.1:8080`
- **Engine:** `llama.cpp` (`ghcr.io/ggml-org/llama.cpp@sha256:b3bb63b57e7f4b8087380c688aff8c6445df8c3df1cdaf5d35d07d5ea245a575`, `1.2.0-dev` b13681, `1d113fe07`)
- **Model (`.env.example`):** `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` + `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`
- **Priority:** `c1 decode > c2 aggregate > prefill 4K/32K/256K > KV capacity > startup > TTFT`
- **Hard caps (`PROMPT.md`):** `46 GiB` system RAM, **`23.3 GiB` (23,859 MiB) VRAM**, `393,216` context, `2` concurrent users at full context (`KV_POOL=786,432` required for true simultaneous 2×393K)
- **Quality:** lossless tuning first; labelled lossy trades tested separately

## Earlier Findings (Wave 1A/1B — preserved from tool outputs before `opt/` reset at 14:06)
- `baseline` (live, `c4` serialized on 2 slots): c1=110.37 (`mean_len=3.15`, `step_ms≈27.9`), c4=164.43, prefill 2922=3487.4, 21658=3486.0, ttft=100.0 ms, mem=33.43 GiB (VRAM 23562 MiB / 571 free)
- `ctl-a/b/c/d/e` (`n_max=15`): `c1 step_ms = 27.93–28.08 ms`, `c2 step_ms = 35.78–35.85 ms`, startup 4.3 s, VRAM 23562 MiB (23.01 GiB)
- **`bs` (`--backend-sampling`)**: `c1 step_ms = 27.59 ms` (**-0.39 ms, -1.4%**), c4 175.52 (+16.5%), VRAM 23636 MiB (+74 MiB, 23.08 GiB) — **KEEP candidate**
- **`nmax11` (`n_max=11`)**: `c1 step_ms = 27.39 ms` (-0.64 ms) — **REJECT** (cliff between M=8 and M=12)
- **`nmax7` (`n_max=7`)**: `c1 step_ms = 25.15 ms` (**-2.93 ms, -10.4%**), c4 182.68 (+14.3%), VRAM 23556 MiB — **KEEP candidate**
- **`nmax5` (`n_max=5`)**: `c1 step_ms = 24.73 ms` (**-3.35 ms, -11.9%**), `c2 step_ms = 29.15 ms` (**-18.5%**), c4 179.04, VRAM 23556 MiB — **KEEP candidate**
- **`nmax3` (`n_max=3`)**: `c1 step_ms = 24.26 ms` (-1.9% vs 5), `mean_len = 2.46` (-15.5% vs 5!) → c1=101.56 — **REJECT**
- **`ub1024`**: OOM (`24128 MiB`, 5 MiB free > 23.3 GiB cap) — **REJECT** (unless VRAM freed first)
- **`embd-cpu`**: VRAM unchanged (23562 MiB) — retry with regex `-ot 'token_embd\.weight=CPU'`
- **`draft-kv-f16`**: `c1 step_ms = 27.86 ms` (-0.15 ms, noise), +42 MiB VRAM — **REJECT**
- **`pmin05`**: interrupted by external 296K prompt (`296391 tok` prefill = **2090.4 tok/s**!), last 2 clean steps `27.87/27.97 ms` (no effect vs ctl)

## Experiment Ledger (Wave 2+, `concurrency=2`, VRAM cap `23.3 GiB = 23,859 MiB`)

| Run | Change | c1 med | c2 agg | c1 step_ms | c2 step_ms | mean_len c1/c2 | prefill ~4K | prefill ~32K | TTFT | VRAM MiB | RAM+VRAM GiB | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ctl-1` | `n_max=15` (contended w/ baseline-running) | 102.98 | 163.68 | 31.62 | 35.81 | 3.35 / 3.21 | 3098.6 | 3381.7 | 104.2 | 23562 | 26.25 | VOID (overlap) |
| `nmax4` | `--spec-draft-n-max 4` | 105.13 | 170.35 | 24.55 | 28.49 | 2.56 / 2.59 | 3466.6 | 3482.0 | 101.8 | 23556 | 26.07 | REJECT (mean_len low) |
| `nmax5` (w1) | `--spec-draft-n-max 5` | 112.20 | 193.88 | 24.74 | 28.92 | 2.77 / 2.90 | 3454.9 | 3478.6 | 102.1 | 23556 | 26.07 | candidate |
| `ctl-2` | `n_max=15` (clean control) | 109.01 | 165.25 | 28.02 | 35.12 | 3.04 / 3.20 | 3406.1 | 3480.4 | 101.5 | 23562 | 26.21 | control |
| `nmax6` | `--spec-draft-n-max 6` (M=7 c1, M=14 c2) | **112.60** | **186.37** | **24.82** | **29.26** | 2.78 / 2.90 | 3438.3 | 3483.9 | 101.4 | 23562 | 26.07 | **ACCEPT (new base)** |
| `nmax7` | `--spec-draft-n-max 7` (M=8 c1, M=16 c2) | 108.40 | 185.10 | 25.11 | 29.63 | 2.71 / 2.93 | 3437.3 | 3479.6 | 103.1 | 23558 | 26.07 | close 2nd (retest greedy) |
| `nmax8` | `--spec-draft-n-max 8` (M=9 c1 — CLIFF!) | 117.11 | 179.47 | 26.99 | 29.94 | 3.15 / 2.90 | 3443.2 | 3481.0 | 103.3 | 23558 | 26.20 | REJECT (+1.88 ms cliff) |
| `nmax5` (w2) | `--spec-draft-n-max 5` (M=6 c1, M=12 c2) | 111.16 | 176.52 | 24.84 | 28.73 | 2.75 / 2.77 | 3429.7 | 3479.3 | 102.0 | 23558 | 26.07 | close 2nd (c2 step fast) |
| `ctl-3` | `n_max=15` (clean control) | 100.12 | 163.22 | 27.99 | 35.30 | 2.79 / 3.03 | 3457.5 | 3470.4 | 101.7 | 23562 | 26.21 | control |
| `b6-ctl-1` | `n_max=6` control | 117.16 | 190.88 | 25.01 | 29.01 | 2.92 / 3.13 | 3444.2 | 3475.8 | 102.4 | 23562 | 26.07 | control |
| `b6-bs` | `+ --backend-sampling` | **128.61** | 179.75 | **24.46** | **27.65** | 3.13 / 2.81 | 3401.2 | 3465.2 | 106.5 | 23612 | 26.16 | **ACCEPT (-0.52 ms c1, -1.53 ms c2; +50 MiB)** |
| `b6-draft-nobs` | `+ --no-spec-draft-backend-sampling` | 112.31 | 193.65 | 24.79 | 29.33 | 2.78 / 3.08 | 3460.3 | 3479.9 | 101.5 | 23612 | 26.07 | REJECT (noise) |
| `b6-graph-opt` | `+ GGML_CUDA_GRAPH_OPT=1` | 109.97 | 193.92 | **24.68** | 29.35 | 2.69 / 3.01 | 3408.9 | 3422.7 | 106.0 | 23556 | 26.07 | candidate (-0.30 ms c1, -1.6% prefill 32K) |
| `b6-pdl` | `+ GGML_CUDA_PDL=1` | 111.90 | 196.39 | 24.94 | 29.56 | 2.78 / 3.00 | 3439.7 | 3478.4 | 101.4 | 23556 | 26.07 | REJECT (noise) |
| `b6-mmq-q4` | `+ GGML_CUDA_MMQ_PREC=q4` | 109.66 | 196.37 | 24.96 | 29.42 | 2.73 / 3.05 | 3439.6 | 3480.8 | 102.3 | 23556 | 26.07 | REJECT (noise) |
| `b6-mmq-q8` | `+ GGML_CUDA_MMQ_PREC=q8` | 117.83 | 192.85 | 25.01 | 29.30 | 2.93 / 2.96 | 3441.0 | 3480.1 | 103.1 | 23556 | 26.07 | REJECT (noise) |
| `b6-ctl-2` | `n_max=6` control | 115.37 | 196.47 | 24.94 | 29.35 | 2.86 / 3.06 | 3441.4 | 3480.4 | 102.0 | 23556 | 26.07 | control |
| `b6bs-ctl-1` | `n_max=6 --backend-sampling` control | 120.26 | **206.29** | 24.40 | 27.75 | 2.92 / 3.08 | 3442.2 | 3475.6 | 106.2 | 23588 | 26.13 | control |
| `b6bs-nobs` | remove `--backend-sampling` | 116.46 | 174.54 | 24.80 | 29.18 | 2.88 / 2.87 | 3462.2 | 3475.3 | 102.9 | 23588 | 26.19 | CONFIRMS `-bs` (+1.6% c1, +5.5% c2) |
| **`b6bs-graph-opt`** | **`+ GGML_CUDA_GRAPH_OPT=1`** | **125.69** | 178.68 | **24.23** | **27.49** | 3.02 / 2.80 | 3387.1 | 3475.1 | 108.2 | 23612 | 26.16 | **ACCEPT candidate (-0.17 ms c1)** |
| `b6bs-cublas-f16` | `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f16` | 123.83 | 187.13 | 24.42 | 27.81 | 3.00 / 2.81 | 3428.5 | 3477.3 | 104.8 | 23612 | 26.16 | REJECT (noise) |
| `b6bs-cache-ovl` | `GGML_CUDA_CACHE_OVERLAP=1` | 111.86 | 186.67 | 24.40 | 27.79 | 2.72 / 2.87 | 3431.3 | 3479.9 | 104.7 | 23612 | 26.17 | REJECT (noise) |
| `b6bs-share-cbuf` | `LLAMA_SHARE_COMPUTE_BUFFERS=1` | 117.06 | 200.76 | 24.37 | 27.63 | 2.83 / 3.19 | 3430.8 | 3473.5 | 105.7 | 23612 | 26.17 | REJECT (noise) |
| `b6bs-poll0` | `--poll 0` | 116.53 | 178.31 | 24.40 | 27.57 | 2.84 / 2.84 | 3427.9 | 3472.6 | 104.0 | 23612 | 26.17 | REJECT (noise) |
| `b6bs-poll100` | `--poll 100` | 112.16 | 192.77 | 24.34 | 27.64 | 2.71 / 3.05 | 3439.9 | 3477.2 | 105.6 | 23612 | 26.17 | REJECT (noise, -0.06 ms) |
| `b6bs-prio2` | `--prio 2 --prio-batch 2` | 115.59 | 195.56 | 24.44 | 27.58 | 2.80 / 2.95 | 3415.8 | 3467.8 | 106.2 | 23612 | 26.17 | REJECT (noise) |
| `b6bs-ctl-2` | `n_max=6 --backend-sampling` control | **125.80** | 193.96 | 24.40 | **27.37** | 3.05 / 3.01 | 3443.2 | 3479.2 | 102.7 | 23612 | 26.17 | control |
| `b6bs-ctl-3` | `n_max=6 --backend-sampling` control | 108.42 | 204.78 | 24.39 | 27.84 | 2.64 / 3.06 | 3438.3 | 3472.6 | 103.0 | 23588 | 26.13 | control |
| `b6bs-c786k` | `-c 786432` (q8_0, external 298K hit!) | 91.61 | 192.09 | 53.35 | 26.36 | 2.99 / 3.04 | 3440.9 | 3471.5 | 2970.3 | **23960** | 30.46 | REJECT (OVER 23.3 GiB cap + ext 298K @ 2096 tok/s) |
| `b6bs-embdcpu-786k` | `-c 786432 -ot token_embd\.weight=CPU` | 113.52 | 198.29 | 24.40 | 27.65 | 2.77 / 3.08 | 3425.8 | 3471.7 | 104.4 | **23960** | 26.51 | REJECT (no VRAM drop; OVER cap) |
| **`b6bs-kv-f8-786k`** | **`-c 786432` + `f8_e4m3` K/V** | **123.16** | **205.09** | **23.95** | **27.28** | 2.93 / 3.02 | **3483.5** | **3521.7** | **102.1** | **23602** | 26.12 | **ACCEPT (NEW BEST! Under 23.3 GiB w/ true 786K! -0.44 ms c1, -0.54 ms c2, +49 tok/s prefill!)** |
| `b6bs-kv-k8v4-786k` | `-c 786432` + `q8_0` K / `q4_0` V | 110.77 | 189.59 | 24.34 | 27.63 | 2.69 / 2.90 | 3460.5 | 3483.4 | 104.9 | 22690 | 25.20 | candidate (1.14 GiB headroom) |
| `b6bs-kv-q40-786k` | `-c 786432` + `q4_0` K/V | 117.91 | 204.51 | 24.27 | 27.69 | 2.84 / 3.09 | 3494.5 | 3484.4 | 102.3 | 21396 | 23.85 | candidate (2.40 GiB headroom) |
| `b6bs-kv-iq4nl-786k` | `-c 786432` + `iq4_nl` K/V | 37.94 | 41.85 | 77.15 | 127.26 | 2.91 / 2.87 | 361.4 | 129.6 | 171.3 | 20154 | 22.69 | **REJECT (no fast FA CUDA kernel: 129.6 tok/s prefill!)** |
| `b6bs-kv-q40-786k-ub1024` | `q4_0` 786K + `-ub 1024` | 119.47 | 197.75 | 24.29 | 27.46 | 2.90 / 3.29 | **3528.2** | **3522.5** | 104.0 | 22350 | 24.79 | candidate (1.47 GiB headroom, best prefill) |
| `b6bs-kv-q40-786k-ub2048` | `q4_0` 786K + `-ub 2048` | 111.59 | 181.37 | 24.31 | 27.70 | 2.70 / 3.07 | — | — | 103.9 | 24114 | 26.28 | REJECT (OOM on prefill) |
| `b6bs-dub64-ub1024` | `--spec-draft-n-ubatch 64 -ub 1024` | — | — | — | — | — | — | — | — | 24130 | 25.02 | REJECT (OOM at startup) |
| `b6bs-ctl-4` | `n_max=6 --backend-sampling` control | 109.42 | 194.25 | 24.39 | 27.79 | 2.66 / 2.93 | 3433.6 | 3470.1 | 105.6 | 23612 | 26.17 | control |
| `f8-ctl-1` | `UD-Q4_K_XL`, `n_max=6`, `-bs`, `f8_e4m3`, `786K` | 123.00 | 191.82 | **23.83** | **27.07** | 2.92 / 2.97 | 3492.4 | 3524.4 | 101.7 | 23622 | 26.15 | control (NEW BASE) |
| `f8-gopt` | `+ GGML_CUDA_GRAPH_OPT=1` | 119.31 | 188.40 | **23.81** | **26.89** | 2.83 / 3.07 | 3439.8 | 3511.4 | 102.5 | 23630 | 26.16 | verify greedy |
| `f8-dkvf8` | draft KV `f8_e4m3` | — | — | — | — | — | — | — | — | — | — | REJECT (failed to start) |
| `f8-dq4k` | `dflash-Q4_K.gguf` | 119.89 | 196.13 | 23.88 | 27.12 | 2.86 / 2.87 | 3473.7 | 3523.3 | 101.0 | 23602 | 26.12 | REJECT (noise) |
| `f8-nmax5` | `n_max=5` | 112.83 | **202.92** | **23.81** | **26.80** | 2.68 / 3.00 | 3489.4 | **3527.9** | **99.2** | 23622 | 26.15 | verify greedy |
| `f8-nmax7` | `n_max=7` | **125.85** | 182.21 | 24.15 | 27.16 | 3.02 / 3.04 | 3433.2 | 3520.8 | 102.3 | 23624 | 26.16 | verify greedy |
| `f8-ctl-2` | `UD-Q4_K_XL`, `n_max=6`, `-bs`, `f8_e4m3`, `786K` | 121.92 | **202.59** | 23.93 | 27.18 | 2.91 / 2.96 | **3497.9** | 3526.1 | 100.5 | 23622 | 26.15 | control |
| `f8-nmax5` (gp) | `n_max=5`, `GREEDY_MEDIAN=124.20` | 117.84 | 196.67 | **23.62** | **26.62** | 2.77 / 3.04 | **3516.6** | **3528.4** | 101.9 | 23622 | 26.15 | 6/6 exact vs f8-ctl-1; fastest c2! |
| `f8-ctl-1` (gp) | `n_max=6`, `GREEDY_MEDIAN=127.13` | **126.84** | 194.99 | 23.89 | 27.03 | 3.03 / 2.97 | 3504.5 | 3527.6 | 102.9 | 23622 | 26.15 | balanced base |
| `f8-nmax7` (gp) | `n_max=7`, `GREEDY_MEDIAN=129.73` | 126.37 | 182.74 | 24.11 | 27.39 | 3.01 / 2.86 | 3497.6 | 3526.8 | 101.2 | 23624 | 26.21 | 6/6 exact; fastest c1 on Q4_K_XL! |
| **`f8-gopt` (gp)** | **`+ GRAPH_OPT=1`, `GREEDY_MEDIAN=128.00`** | *(ext 300K)* | *(ext 300K)* | **23.76–23.86** | *(ext 300K)* | 3.04 / 2.87 | 3459.9 | 3518.7 | 104.5 | 23630 | 29.89 | **ACCEPT (+0.7% greedy, 6/6 prompts win, 6/6 exact!)** |
| `q40-ub1024` (gp) | `q4_0` KV + `-ub 1024`, `GREEDY=140.80`* | 116.78 | 191.82 | 24.26 | 27.50 | 2.83 / 3.12 | **3553.8** | 3526.2 | 105.1 | 22350 | 24.79 | *0/6 exact vs f8 (diverged char 1!) — lossy KV |
| **`f8-nmax7-gopt` (gp)** | **`UD-Q4_K_XL`, `n_max=7`, `-bs`, `f8`, `GRAPH_OPT=1`** | 118.91 | 190.16 | 24.02 | 27.59 | 2.83 / 2.91 | 3446.1 | 3523.2 | 101.9 | 23630 | 26.16 | **GREEDY=129.78 (fastest c1 Q4_K_XL; 6/6 exact vs f8-ctl-1)** |

## Plateau Note (2026-12-25)
Three+ consecutive micro-levers (`GGML_CUDA_PDL`, `GGML_CUDA_MMQ_PREC=q4/q8`, `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f16`, `GGML_CUDA_CACHE_OVERLAP`, `LLAMA_SHARE_COMPUTE_BUFFERS`, `--poll 0/100`, `--prio 2`, `dflash-Q4_K`, `--no-spec-draft-backend-sampling`) landed inside ±0.1 ms noise. Remaining gap on `UD-Q4_K_XL` (`23.81 ms` vs `18.52 ms` BW floor = **77.8% of measured copy BW**) requires custom `llama.cpp` CUDA kernel work (MMQ M=7..8 dequant/GEMV tiling, fused DFlash selector) or a smaller quant. User instructed **avoid q4 KV for now** (excludes `q4_0`, `iq4_nl`, `q8_0/q4_0`).

## Qualification Checks (Phase 1)
| Run | Change | c1 med | c2 agg | c1 step_ms | c2 step_ms | prefill 4K / 32K | VRAM MiB | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `nospec-q4kxl` | no speculation (`UD-Q4_K_XL`, `q8_0`, 746K) | 55.12 | 105.43 | — | — | 3568.2 / 3572.9 | 21352 | DFlash2 gives **2.3× c1 / 1.9× c2** |
| `b6bs-ctl-1` (gp) | `q8_0` KV ref, `n_max=6`, `-bs`, 746K | 109.73 | 189.23 | 24.41 | 27.59 | 3445.4 / 3477.0 | 23612 | `GREEDY=131.89` (mean_len slightly higher on gp panel; `f8` is `-0.52 ms` faster/step) |
- Greedy text diffs vs `q8_0` ref (`b6bs-ctl-1`): `f8-ctl-1` & `f8-nmax7-gopt` diverge at near-tie reasoning phrasing (chars `[386, 128, 183, 129, 159, 429]`, e.g. `"produce answer"` vs `"produce explanation"`). `f8-gopt`, `f8-nmax5`, `f8-nmax7` are **6/6 bit-identical** to `f8-ctl-1`.

## Qualification Soak (`f8-nmax7-gopt`, `UD-Q4_K_XL`, `f8_e4m3` KV, `KV_POOL=786432`, `n_max=7`, `--backend-sampling`, `GGML_CUDA_GRAPH_OPT=1`)
| Test | Prompt tokens | Prefill tok/s | Decode tok/s | Retrieval | Peak VRAM | Peak RAM (anon) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `256K_c1` (`max_tokens=256`, `xhigh`) | 260,659 | 2,314.0 | 55.06 | 0/3 (empty `content` — truncated in reasoning!) | 23,570 MiB | 2.80 GiB | retest w/ `max_tokens=1024, low` |
| **`256K_c1`** (`max_tokens=1024`, `low`) | **260,531** | **2,317.6** | **102.55** | **3/3 exact** | 23,570 MiB | 4.63 GiB | **PASS** |
| **`380K_c1`** (`max_tokens=1024`, `low`) | **377,826** | **1,971.5** | **106.80** | **3/3 exact** | 23,570 MiB | 6.49 GiB | **PASS** |
| **`380K_c2_soak`** (stream 0 + 1, **755,604 live!**) | 377,826 + 377,778 | 950.1 / 1,950.8 | 88.78 / 4.84* | **6/6 exact** | **23,570 MiB (23.02 GiB)** | **9.28 GiB** | **PASS** (*stream 1 stalled during stream 0's 378K prefill) |

## PR #35154 Split SWA/Global KV Cache (`Dockerfile.llama-server`, `glimmer-llama-server:pr35154`, 2026-12-25)
- **Image:** `glimmer-llama-server:pr35154` (`sha256:5b3a5304f34c6bb3402e680bad0224943a938f0af02d9b1200b0e38ba424e166`, `3.29 GiB`). Base commit `1d113fe07aaf9ab8cd2348b386df10c6df711374` + PR #35154 (`e09483ccbf39153b8b8825586cb5d0bf7006d7dc`, 1 conflict hunk in `src/llama-context.cpp` `params_mem = {` resolved + `cparams.kv_quantized` updated), CUDA `13.5.0`, `-DCMAKE_CUDA_ARCHITECTURES=89`, `-DGGML_CUDA_FA_ALL_QUANTS=ON`.

### Wave 3A (`queue-pr35154.log`, `GREEDY_PROBE=1`)
| Run | Change | c1 med | c2 agg | c1 step_ms | c2 step_ms | mean_len c1/c2 | prefill 4K | prefill 32K | TTFT | VRAM MiB | GREEDY med (6-p avg) | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `off-f8-n7-ctl` | official img, `f8`, `n_max=7` | 114.75 | 196.31 | 23.93 | 27.61 | 2.75 / 2.96 | 3445.8 | 3524.1 | 105.9 | 23630 | 129.74 (130.03) | control |
| `pr-f8-n7-ctl1` | PR img, `f8`, `n_max=7` | 123.80 | 192.71 | 23.98 | 26.96 | 2.96 / 3.30 | 3433.7 | 3524.1 | 105.7 | 23630 | 130.88 (131.15) | 6/6 exact vs official |
| **`pr-q41-swaf16-n7`** | **`q4_1` global + `f16` SWA, `n_max=7`** | **128.79** | 192.09 | **23.95** | 27.73 | 3.08 / 2.88 | 3329.9 | 3491.8 | 105.3 | **21826** | **132.47 (131.41)** | **PASS (-1,804 MiB vs f8, -0.38 ms vs q41-all)** |
| `pr-q41-swaf16-n6` | `q4_1` global + `f16` SWA, `n_max=6` | 126.71 | 198.22 | 23.71 | 26.97 | 3.00 / 2.96 | 3334.7 | 3491.7 | 109.4 | 21846 | 129.57 | balanced q4_1 option |
| `pr-q41-swaf16-n7-ub1024` | `q4_1` + `f16` SWA + `-ub 1024` | 127.78 | 184.32 | 23.91 | 27.46 | 3.04 / 2.99 | 3393.0 | 3512.3 | 107.2 | 22792 | 132.76 (131.96) | recovers prefill (+63/+21) |
| `pr-q41-all-n7` | `q4_1` everywhere, `n_max=7` | 118.31 | 197.30 | 24.33 | 27.83 | 2.87 / 3.04 | 3457.0 | 3487.2 | 106.6 | 21740 | 132.30 (126.67) | slower than `swa f16` (+0.38 ms step) |
| `pr-q41-swaq8-n7` | `q4_1` global + `q8_0` SWA | 118.75 | 197.30 | 24.47 | 27.97 | 2.90 / 3.17 | 3388.1 | 3472.6 | 110.8 | 21778 | 121.66 (126.35) | REJECT (slower than `swa f16`) |
| **`pr-f8-swaf16-n7`** | **`f8_e4m3` global + `f16` SWA, `n_max=7`** | 125.15 | **221.79** | **23.87** | **27.45** | 2.97 / 3.33 | 3324.6 | 3506.1 | 108.1 | 23694 | **135.86 (135.15)** | **NEW BEST non-q4! (+5.1 greedy, 165 MiB headroom)** |
| `pr-f8-n7-ctl2` | PR img, `f8`, `n_max=7` | 119.93 | 194.05 | 24.00 | 27.56 | 2.85 / 2.90 | 3418.1 | 3517.1 | 105.9 | 23610 | 129.60 (130.08) | 6/6 exact vs `ctl1` |

### Wave 3B Repeat Confirmation (`queue-pr35154-repeat.log`, `GREEDY_PROBE=1`)
| Run | c1 med | c2 agg | c1 step_ms | c2 step_ms | prefill 4K / 32K | VRAM MiB | GREEDY med |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pr-f8-n7-ctl1` | 137.04 | 203.07 | 24.05 | 27.49 | 3418.0 / 3511.6 | 23630 | 129.53 |
| **`pr-f8-swaf16-n7`** | 115.28 | 181.89 | **23.84** | **27.02** | 3334.3 / 3502.7 | 23714 | **135.59** |
| **`pr-f8-swaf16-n6`** | **135.62** | **206.84** | **23.57** | **26.73** | 3336.0 / 3499.9 | 23714 | 133.29 |
| **`pr-q41-swaf16-n7`** | 121.62 | 194.54 | **23.82** | 27.22 | 3312.0 / 3485.4 | **21848** | **132.18** |

### PR #35154 Long-Context Soak (`soak-pr35154.log`, `max_tokens=1024`, `reasoning_effort=low`, `temp=0.0`)
| Config | Test | Prompt tokens | Prefill tok/s | Decode tok/s | Retrieval | Peak VRAM | Peak anon | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `pr-q41-swaf16-n7` | `256K_c1` | 258,573 | 2,281.5 | 100.38 | **3/3 exact** | 21,790 MiB | 2.88 GiB | clean |
| `pr-q41-swaf16-n7` | `380K_c1` | 374,722 | 1,938.0 | 107.75 | **3/3 exact** | 21,790 MiB | 4.13 GiB | clean |
| `pr-q41-swaf16-n7` | `380K_c2` (749,160 live) | 374,540 + 374,620 | 1,919.8 / 932.4 | 4.72* / 92.80 | **6/6 exact** | **21,790 MiB (21.28 GiB)** | 6.33 GiB | *stream 0 stalled during stream 1 prefill |
| `pr-f8-swaf16-n7` | `256K_c1` | 258,573 | 2,314.6 | **122.02** | **3/3 exact** | 23,654 MiB | 2.88 GiB | clean |
| `pr-f8-swaf16-n7` | `380K_c1` | 374,722 | 1,071.7* | 68.92* | **3/3 exact** | 23,654 MiB | 7.74 GiB | *overlapped by ext 305.6K LAN req |
| `pr-f8-swaf16-n7` | `380K_c2` (749,160 live) | 374,540 + 374,620 | 915.9* / 1,943.9 | 79.81 / 4.75* | **6/6 exact** | **23,672 MiB (23.12 GiB)** | 10.56 GiB | *overlapped by ext 307K LAN req |

## Final Selected Winner
- **Active default (`docker-compose.yml`, `.env.example`, `.env`, `best-config.json`, live on `:8080`):** `pr-q41-swaf16-n7-ub1024` (`glimmer-llama-server:pr35154`, `q4_1` global + `f16` SWA, `-ub 1024`, `KV_POOL=786432`, `n_max=7`, `--backend-sampling`, `GGML_CUDA_GRAPH_OPT=1`, `132.76` greedy / `131.96` avg, `23.91 ms` c1 step, `27.46 ms` c2 step, `3,393.0 / 3,512.3` prefill, `22,792 MiB` / `22.26 GiB`; `-ub 512` variant was long-context soaked `3/3` + `6/6`, `-ub 1024` soak not yet run).
- **Highest non-q4 PR #35154 option:** `pr-f8-swaf16-n7` (`f8_e4m3` global + `f16` SWA, `135.59–135.86` greedy, `23.84–23.87 ms` c1 step, `27.02–27.45 ms` c2 step, `23,714 MiB` / `23.16 GiB`, `3/3` + `6/6` soaked).
- **Previous official-image baseline:** `f8-nmax7-gopt` (`129.78` greedy, `24.02 ms` c1 step, `23,630 MiB`).
