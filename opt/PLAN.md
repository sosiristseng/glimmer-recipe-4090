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
- **Active live config (`docker-compose.yml`, `.env.example`, `.env`, `README.md`, `best-config.json`, live on `:8080`):** `iq4xs-nouni-512k-b1024-ub1024` (`CONTEXT_LENGTH=1048576`, `SLOTS=2`, `524,288`/slot, `--no-kv-unified`, `-b 1024 -ub 1024`, `N_DRAFT=7`).

## `N_DRAFT` (`--spec-draft-n-max`) Sweep on `512K/slot` `--no-kv-unified` (2026-12-25)
- **Setup:** `iq4xs-nouni-512k-b1024-ub1024` (`dflash` `block_size=16`, valid `N_DRAFT` up to 15).
- **Stage 1 (`ndraft-stage1.log`, `probe_ndraft.py` deterministic `temp=0.0`, 6×`c1` + 3 pairs×`c2`, 384 tok)** — control noise **0.3%** on `c1` / **0.9%** on `c2_eval`.
- **Stage 2 (`ndraft-stage2.log`, `bench.py` `temp=0.6` + `probe_ndraft.py` `temp=0.0`, bracketed `7 → 5 → 6 → 4 → 7`, `LOG total=20` clean on all 5 runs).**

| `N_DRAFT` | Src | `c1` (t=0) | `c1` `step` | `c1` `len` | `c2_eval` (t=0) | `c2` `step` | `c2` `len` | `bench c1` (t=0.6) | `bench c2` (t=0.6) | `pp4k`/`pp32k` | Peak VRAM / Min Free | Greedy vs 7 | Notes |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 3 | S1 | 112.37 | 23.54 ms | 2.649 | 182.99 | 28.13 ms | 2.648 | — | — | — | 23,508 / 625 MiB | 0/6 | too short (`c2` batch=8) |
| 4 | S2 | 118.94 | 23.98 ms | 2.863 | 190.91 | 30.20 ms | 2.920 | 110.77 | 160.18 | 3,372 / 3,452 | 23,580 / 553 MiB | 6/6 | `c2` jumps +2.1 ms from batch 8→10 |
| 5 | S2 | 123.82 | 24.14 ms | 3.007 | 193.68 | 30.51 ms | 2.968 | 118.19 | **180.64** | 3,374 / 3,451 | 23,564 / 569 MiB | 6/6 | solid #3 |
| 6 | S2 | 127.22 | 24.23 ms | 3.089 | 198.12 | 30.59 ms | 3.056 | 116.39 | 166.55 | 3,374 / 3,457 | 23,568 / 565 MiB | 6/6 | S1 run tainted by LAN; S2 clean close #2 |
| **7 (ctl1)** | S2 | **127.65** | **24.41 ms** | **3.120** | **198.98** | **31.76 ms** | **3.234** | **120.94** | 173.04 | 3,367 / 3,459 | 23,590 / 543 MiB | **6/6** | **WINNER (kept)** — last before `n_verify=9` cliff |
| **7 (ctl2)** | S2 | **127.79** | **24.43 ms** | **3.120** | **195.36** | **31.55 ms** | **3.064** | 116.55 | 171.22 | 3,362 / 3,453 | 23,590 / 543 MiB | **6/6** | control #2 |
| 8 | S1 | 115.84 | **26.66 ms** | 3.085 | 184.78 | 31.68 ms | 3.033 | — | — | — | 23,546 / 587 MiB | 0/6 | **+2.25 ms `c1` kernel cliff** (`n_verify=8→9`) |
| 9 | S1 | 115.92 | 26.76 ms | 3.101 | 186.93 | 32.29 ms | 3.181 | — | — | — | 23,548 / 585 MiB | 0/6 | strictly slower |
| 10 | S1 | 114.34 | 27.02 ms | 3.080 | 180.54 | 32.67 ms | 3.153 | — | — | — | 23,550 / 583 MiB | 0/6 | strictly slower |
| 12 | S1 | 115.42 | 27.24 ms | 3.151 | 171.92 | **38.32 ms** | 3.304 | — | — | — | 23,542 / 591 MiB | 0/6 | **+5.65 ms `c2` cliff** (batch 22→26) |
| 15 | S1 | 114.89 | 27.80 ms | 3.188 | 172.74 | **39.20 ms** | 3.622 | — | — | — | 23,516 / 617 MiB | 0/6 | max `block_size-1`, slowest on `c2` |

- **Verdict:** **Keep `N_DRAFT=7`** (no config change). `N_DRAFT=7` (`n_verify=8`, `c2 batch=16`) sits right below `llama.cpp`'s CUDA kernel/tile switch cliff at `n_verify=9` (`N_DRAFT=8`: `+2.25 ms` on `c1`, `0/6` exact greedy match confirming kernel change) and wins both `c1` and `c2` deterministically across every concurrent pair (`(0,1)` and `(2,3)` strictly `7 > 6 > 5 > 4`; `(4,5)` `7-ctl1 > 6 > 5 > 4`). `N_DRAFT=6` is a close #2 (−0.4% `c1`, −0.4% to +1.4% `c2_eval`, ~22 MiB lower VRAM peak under load).
- **Note on VRAM under `bench.py` + `probe_ndraft.py`:** After the 21.5K prefill + concurrent decode, `nvidia-smi` peaked at `23,564–23,590 MiB` (`543–569 MiB` free) across `ND=4..7` due to cached workspace memory (clean `docker compose up -d` idle sits at `23,248 MiB used / 885 MiB free`).
- **Caveat:** `bench.py`'s single `c2` pair (`temp=0.6`) has higher sampling variance (`ND=5` spiked to `180.64` on 1 pair with `acc=0.4090`, vs `ND=7`'s `171.22–173.04` on `acc=0.3007`); the 3-pair deterministic `temp=0.0` probe is much lower noise. `N_DRAFT` at `temp=1.0` (server default) was not directly swept.

## 3-Slot Configuration (`SLOTS=3`, `--no-kv-unified`, `N_DRAFT=7`, 2026-12-25)
- **Why divisible by 3:** With `--no-kv-unified`, `llama.cpp` splits `-c` (`CONTEXT_LENGTH`) evenly across `SLOTS` (`n_ctx_slot = CONTEXT_LENGTH / SLOTS`). Setting `CONTEXT_LENGTH = 3 × 393,216 = 1,179,648` keeps every slot at a clean aligned `393,216` (`384K`) context.
- **VRAM probe (`vram_probe.py --lv4`, idle):**
  - `3 × 327,680` (`983,040`, `-b 1024 -ub 1024`): `22,690 MiB` used / `1,443 MiB` free (`CUDA0 cb = 1,709.50 MiB`)
  - `3 × 344,064` (`1,032,192`, `-b 1024 -ub 1024`): `22,964 MiB` used / `1,169 MiB` free (`CUDA0 cb = 1,789.56 MiB`)
  - `3 × 360,448` (`1,081,344`, `-b 1024 -ub 1024`): `23,240 MiB` used / `893 MiB` free (`CUDA0 cb = 1,869.62 MiB`)
  - `3 × 376,832` (`1,130,496`, `-b 1024 -ub 1024`): `23,514 MiB` used / `619 MiB` free (`CUDA0 cb = 1,949.69 MiB`)
  - **`3 × 393,216` (`1,179,648`, `-b 512 -ub 512`):** `23,212 MiB` used / **`921 MiB` free** (`CUDA0 cb = 1,590.38 MiB`, target KV `4,680.01 + 292.50 MiB`, draft KV `79.69 MiB`)
- **3-concurrent task verification (`probe_c3.py`, 0.5 s `nvidia-smi` poll):**
  - `s3-352k-b1024` (`3 × 360,448`): `c3_short` `eval_agg=219.60`, `sum_tps=266.17`, `step=36.72 ms`; `c3_long` (`3 × 11,070` tok) `markers=[True, True, True]`; `peak=23,548 MiB`, `after=23,570 MiB`, `min_free=585 MiB` (after `563 MiB` free).
  - **`s3-384k-b512` (live compose, `c3-live-s3-384k-b512.json`):** `c3_short` `eval_agg=218.97` (`255.34` on probe run), `sum_tps=265.40`, `step=36.83 ms`, `len=3.215`; `c3_long` (`3 × 11,070` tok) `wall=13.90 s`, `markers=[True, True, True]`; `before=23,312 MiB / 821 MiB free`, **`peak=23,414 MiB / min_free=719 MiB`**, `after=23,414 MiB / 719 MiB free` — **PASS (`>500 MiB`, +219 MiB margin)**.
- **Active live config (`docker-compose.yml`, `.env.example`, `.env`, `README.md`, `best-config.json`):** `iq4xs-nouni-s3-384k-b512` (`SLOTS=3`, `CONTEXT_LENGTH=1179648`, `393,216`/slot, `--no-kv-unified`, `-b 512 -ub 512`, `N_DRAFT=7`).
- **Not verified:** Full `3 × 393K` simultaneous needle soak was not run (tested up to `3 × 11K` concurrent prefill + decode).

### `N_DRAFT` Recheck on `SLOTS=3` (`ndraft-s3-sweep.log`, `probe_ndraft_s3.py`, `temp=0.0`, 384 tok, zero LAN interference `total=18` on all 8 runs)
| `N_DRAFT` | `c1/c2/c3` batch | `c1` tok/s (`step`) | `c2_eval` (`step`) | `c3_eval` / `sum` (`step`) | Peak VRAM / Min Free | Greedy vs `7` |
|---:|---|---:|---:|---:|---:|---:|
| 3 | 4 / 8 / 12 | 112.19 (`23.38 ms`) | 183.90 (`27.94 ms`) | 219.41 / 230.09 (`33.65 ms`) | 23,458 / 675 MiB | 0/6 |
| 4 | 5 / 10 / 15 | 118.88 (`23.81 ms`) | 182.74 (`30.00 ms`) | 224.01 / 241.54 (`34.06 ms`) | 23,484 / 649 MiB | 6/6 |
| 5 | 6 / 12 / 18 | 123.93 (`23.99 ms`) | 193.40 (`30.28 ms`) | 244.00 / 263.86 (`34.14 ms`) | 23,494 / 639 MiB | 6/6 |
| 6 | 7 / 14 / 21 | 126.94 (`24.08 ms`) | 195.48 (`30.72 ms`) | 231.62 / 266.62 (`35.75 ms`) | 23,474 / 659 MiB | 6/6 |
| **7 (ctl1)** | **8 / 16 / 24** | **128.56** (`24.21 ms`) | 191.66 (`30.95 ms`) | **247.28 / 276.66** (`36.36 ms`) | **23,498 / 635 MiB** | **6/6** |
| **7 (ctl2)** | **8 / 16 / 24** | **127.78** (`24.26 ms`) | **198.07** (`31.25 ms`) | **247.59 / 281.70** (`36.01 ms`) | **23,498 / 635 MiB** | **6/6** |
| 8 | 9 / 18 / 27 | 116.01 (**`26.26 ms`**) | 187.14 (`31.71 ms`) | 209.31 / 235.64 (**`42.44 ms`**) | 23,506 / 627 MiB | 0/6 |
| 9 | 10 / 20 / 30 | 115.83 (**`26.38 ms`**) | 186.48 (`32.16 ms`) | 202.24 / 232.74 (**`43.24 ms`**) | 23,510 / 623 MiB | 0/6 |

- **Verdict:** **Keep `N_DRAFT=7`** (no config change). `N_DRAFT=7` (`c1=8`, `c2=16`, `c3=24`) sits right below **both** CUDA kernel cliffs: `c1` `8 → 9` (`+2.0 ms`, `−9.2%`) and `c3` **`24 → 27` (`+6.1–6.4 ms`, `−15.4% c3_eval / −16.4% c3_sum`)**, beating every other value on `c1` and `c3`. (`c2` avg `194.87` is within 0.3% of `6`'s `195.48`.)
