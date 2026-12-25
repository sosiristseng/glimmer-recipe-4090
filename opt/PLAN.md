# Optimization Plan & Experiment Log — Muse-Glimmer-1.5-30B (llama.cpp, RTX 4090)

## Targets & Constraints
- **Live port:** `http://127.0.0.1:8080`
- **Engine:** `glimmer-llama-server:pr35154` (base `1d113fe07aaf9ab8cd2348b386df10c6df711374` + PR #35154 `e09483ccbf39153b8b8825586cb5d0bf7006d7dc`, CUDA 13.5.0, `SM 89`, `GGML_CUDA_FA_ALL_QUANTS=ON`)
- **Model (`.env.example`):** `Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf` + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` + `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`
- **Priority:** `c1 decode > c2 aggregate > prefill 4K/32K/256K > KV capacity > startup > TTFT`
- **Hard caps:** `46 GiB` system RAM, **`23.3 GiB` (23,859 MiB) VRAM** (`≥ 600 MiB` free → `≤ 23,533 MiB` used on 24,133 MiB usable), `2` concurrent users at full context

## Non-Unified KV (`--no-kv-unified`) & Context Extension (`UD-IQ4_XS`, 2026-12-25)
- **Model:** `Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf` (`14.5898 GiB`, `dense+lm = 14.9512 GB`, `CUDA0 model buffer = 14,258.56 MiB`, `token_embd` already on CPU).
- **Hardware VRAM:** RTX 4090 reports `24,564 MiB` total / `24,133 MiB` usable (`used + free`). Target: **`memory.free >= 600 MiB`** (`memory.used <= 23,533 MiB`).
- **Key caveat in llama.cpp:** with `--no-kv-unified`, `--kv-unified-per-slot` is removed/unused and `-c` (`CONTEXT_LENGTH`) is still the **total** context divided evenly across `SLOTS` (`n_ctx_slot = CONTEXT_LENGTH / SLOTS`).
- **Why `--no-kv-unified` saves VRAM:** `CUDA0 compute buffer` shrinks by **392.03 MiB** at `-ub 512` (`1,597.55 → 1,205.52 MiB`) and **199.03 MiB** at `-ub 256` (`1,185.67 → 986.64 MiB`) because per-slot attention masks scale with `n_ctx_slot × ub` instead of `KV_POOL × ub` (SWA KV +19.5 MiB, draft KV +5.3 MiB; net **−370 MiB** at `393K/slot -ub 512`, **−566 MiB** at `576K/slot -b 512 -ub 512`).
- **Batch size (`-b`) lever:** lowering `-b` to match `-ub` saves extra runtime VRAM outside `CUDA0 compute buffer` (`-b 2048 → 512` at `608K/slot -ub 512` saved **194 MiB**; `-b 2048 → 256` at `608K/slot -ub 256` saved **226 MiB**).
- **Empirical `cb` scaling:** `cb_slope (MiB / 1K ΔC) = 2.0 + 2.0 × (ub / 1024)` (`1.0` from `n_ctx_total` + `ub/512` from `n_ctx_slot`, verified by `np=1` vs `np=2` at `608K`).

### Controlled A/B Frontier (`queue-nouni.log`, `UD-IQ4_XS`, `q4_1` global + `f16` SWA, `SLOTS=2`, `N_DRAFT=7`, `GRAPH_OPT=1`, `--backend-sampling`)
| Run | `kv_unified` | `CONTEXT`/slot | `-c` (`CONTEXT_LENGTH`) | `-b`/`-ub` | c1 med | c2 agg | c1 `step_ms` | c2 `step_ms` | `pp4k` | `pp32k` | Greedy med | Peak VRAM / Min Free | Notes |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `iq4xs-uni-393k-ub512` | `true` | 393,216 | 786,432 | 2048/512 | 127.87 | **204.82** | 24.30 | **27.84–27.86** | 3,263.3 | 3,464.2 | 134.68 | 21,898 / 2,235 MiB | control #1 |
| `iq4xs-nouni-393k-ub512` | `false` | 393,216 | 786,432 | 2048/512 | 117.39 | 183.04 | 24.32 | 30.35–31.27 | 3,296.6 | 3,430.5 | 127.63 | 21,538 / 2,595 MiB | −360 MiB; c2 +2.5–3.4 ms |
| **`iq4xs-nouni-512k-b1024-ub1024`** | `false` | **524,288** | **1,048,576** | **1024/1024** | 118.13 | 176.61 | **24.09** | 30.95–31.23 | **3,375.2** | **3,460.8** | 127.83 | 23,528 / **605 MiB** | **ACTIVE COMPOSE DEFAULT** |
| `iq4xs-nouni-576k-b512-ub512` | `false` | 589,824 | 1,179,648 | 512/512 | 126.41 | 176.82 | 24.27 | 30.59–31.24 | 3,291.6 | 3,408.9 | — | 23,458 / **675 MiB** | **2×589K soaked 6/6!** |
| `iq4xs-nouni-584k-b512-ub512` | `false` | 598,016 | 1,196,032 | 512/512 | 120.69 | 168.95 | 24.23 | 30.35–31.42 | 3,251.2 | 3,397.0 | 127.55 | 23,546 / 587 MiB | passes 600 MB SI (572 MiB) |
| `iq4xs-nouni-624k-b256-ub256` | `false` | 638,976 | 1,277,952 | 256/256 | 114.54 | 182.30 | 24.26 | 30.79–31.23 | 3,028.3 | 3,112.7 | 127.61 | 23,548 / 585 MiB | passes 600 MB SI (572 MiB) |
| `iq4xs-nouni-640k-b128-ub128` | `false` | 655,360 | 1,310,720 | 128/128 | 114.22 | 173.73 | 24.29 | 30.87–31.29 | 2,506.2 | 2,557.9 | 135.93 | 23,524 / **609 MiB** | max practical `>= 600 MiB` free |
| `iq4xs-uni-393k-ub512-ctl2` | `true` | 393,216 | 786,432 | 2048/512 | 117.69 | **194.28** | 24.40 | **27.91–28.01** | 3,289.6 | 3,458.1 | 134.86 | 21,864 / 2,269 MiB | control #2 (6/6 exact vs ctl1) |

- **Micro-levers checked at `640K` (`-b 128 -ub 128`):** `GRAPH_OPT=0` saves 0 MiB (−3.2% pp); removing `--backend-sampling` saves 18 MiB; `--spec-draft-n-ubatch 16` saves 8 MiB (−3.8% pp); `-b 64 -ub 64` reaches `648K` (671 MiB free warm) / `652K` nobs (647 MiB free warm) but drops 4K pp to ~1,731–1,768 tok/s.
- **Greedy equivalence:** `uni` controls are 6/6 identical to each other; `nouni-393k/512k/584k/624k` are 6/6 identical to each other; `uni` vs `nouni` diverges only at near-tie reasoning phrasing (chars `[337, 246, 118, 154, 159, 145]`).

### Full-Context Soak (`iq4xs-nouni-576k-b512-ub512`, `soak-576k.log`)
- **Test:** `2 × ~589.5K` concurrent needle retrieval (`589,526 + 589,510 = 1,179,036` live tokens = **99.95% of `2 × 589,824`**), `max_tokens=1024`, `reasoning_effort=low`, `temp=0.0`.
- **Result:** **6/6 exact** (`3/3` + `3/3`), `wall_s = 996.85 s`, `peak_vram_used = 23,458 MiB`, **`min_vram_free = 675 MiB`**, `peak_anon = 9.98 GiB`, **PASS** (an external 329K LAN request also completed on slot 0 between the two soak streams with zero VRAM creep or preemption).
- **Active live config (`docker-compose.yml`, `.env.example`, `.env`, `README.md`, `best-config.json`, live on `:8080`):** `iq4xs-nouni-512k-b1024-ub1024` (`CONTEXT_LENGTH=1048576`, `SLOTS=2`, `524,288`/slot, `--no-kv-unified`, `-b 1024 -ub 1024`).
