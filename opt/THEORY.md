# Theoretical Ceilings — Muse-Glimmer-1.5-30B on RTX 4090

Measured hardware (2026-12-25, `nvcc -O3 -arch=sm_89`, idle GPU, CUDA 13.1/13.5, driver 620.73.04):
- **GPU:** NVIDIA GeForce RTX 4090, 128 SMs, 72.0 MiB L2, 24,131.9 MiB usable VRAM (23.57 GiB), SM 8.9, 450 W cap.
- **Clocks:** mem 10501 MHz (384-bit, 1008.1 GB/s spec peak), core max 3120 MHz.
- **Memory bandwidth:** `cudaMemcpyD2D` (1 GiB) median **906.3 GB/s** (max 908.3 GB/s, 89.9% of spec).
- **Compute throughput (cuBLAS):**
  - FP16 GEMM (FP32 acc): **161.3 TFLOPS** (4096³) / **165.4 TFLOPS** (8192³)
  - FP16 GEMM (FP16 acc): **229.0 TFLOPS** (4096³) / **226.4 TFLOPS** (8192³)
  - BF16 GEMM (FP32 acc): **174.4 TFLOPS** (4096³) / **176.5 TFLOPS** (8192³)
  - INT8 GEMM (INT32 acc): **571.4 TOPS** (4096³) / **662.4 TOPS** (8192³)

## Architecture (GGUF headers)
- **Target (`muse-glimmer`):** Dense, 52 layers (`d_model=6656`, `d_ff=19968`, 32 Q / 2 KV heads, `head_dim=128`, `vocab=202048`).
- **Active linear params (incl. LM head):** `26.51B` (`53.02 GFLOPs/tok`).
- **SWA pattern:** `[True, True, True, False] × 13` → **39 SWA layers** (`window=2048`), **13 full-attention layers**.
- **Full-layer KV bytes/token:** `13 × 2 × 2 × 128 = 6,656` elems/tok:
  - `f16`: `13,312 B/tok` (4.88 GiB / 393K)
  - `q8_0`: **`7,072 B/tok`** (2.59 GiB / 393K, **5.18 GiB** for true `2 × 393,216 = 786,432` pool)
  - `f8_e4m3`: `~6,656 B/tok` (2.44 GiB / 393K)
  - `q4_0`: **`3,744 B/tok`** (1.37 GiB / 393K, **2.74 GiB** for `786,432` pool)
- **Draft (`dflash`):** 5 layers (all SWA=2048, 8 KV heads, non-causal), `block_size=16`, `n_extract=5` (`[2, 14, 26, 38, 50]`). Total tensor bytes: **1.8709 GB** (1.4377 GB Q4_K + 0.4318 GB BF16 + 0.0014 GB F32). Both `Q4_K_M` and `Q4_K` GGUFs have identical byte totals.

## Step Bytes & Ceilings (906.3 GB/s BW, `ceiling.py`)
- **`UD-Q4_K_XL`** (`dense 14.1602 GB + lm_head 0.7565 GB = 14.9167 GB`, `token_embd 0.7565 GB` excluded on decode; `+ draft 1.8709 GB` = **`16.7876 GB/step`** → **`18.52 ms/step`** BW floor):
  - No-spec (c1): **61 tok/s** (4K) / **60** (32K) / **54** (256K) / **51** (384K)
  - DFlash `mean_len=2.46` (c1): **133 tok/s** (4K) / **114** (384K)
  - DFlash `mean_len=3.00` (c1): **162 tok/s** (4K) / **139** (384K)
  - DFlash `mean_len=3.15` (c1): **170 tok/s** (4K) / **146** (384K)
  - DFlash `mean_len=3.50` (c1): **189 tok/s** (4K) / **162** (384K)
  - DFlash `mean_len=4.00` (c1): **216 tok/s** (4K) / **185** (384K)
  - DFlash `mean_len=3.15` (c2 agg): **610 tok/s** (4K) / **471** (384K) (verify weight-reuse bound)
- **`UD-IQ4_XS`** (`decode_read = 14.9512 GB`, slightly heavier than `UD-Q4_K_XL` due to Q5_K/Q6_K attention).
- **`GSQ-RCO-IQ3_S`** (lossy quant trade; `dense 10.0175 GB + lm_head 0.7144 GB = 10.7319 GB`, `token_embd 2.6897 GB BF16` excluded on decode; `+ draft 1.8709 GB` = **`12.6028 GB/step`** → **`13.91 ms/step`** BW floor):
  - No-spec (c1): **84 tok/s**
  - DFlash `mean_len=3.15` (c1): **226 tok/s** (short ctx)
- **Prefill ceiling (50% MFU of 662.4 TOPS INT8 = 331.2 TOPS; `26.51B` linear + `106,496·L` full attn):**
  - 4K: **6,196 tok/s** | 32K: **5,861 tok/s** | 128K: **4,945 tok/s** | 256K: **4,092 tok/s** | 384K: **3,490 tok/s**
- **Stretch goal check (`> 100 tok/s c1`):** Achievable and already exceeded (~112 tok/s at `n_max=5`) with DFlash2 on RTX 4090!
- **Hard caps (`PROMPT.md`):** **`46 GiB` system RAM**, **`23.3 GiB` (`23,859 MiB`) VRAM**, `393,216` context, `2` concurrent users at full context (`KV_POOL=786,432` required for true simultaneous full context).
