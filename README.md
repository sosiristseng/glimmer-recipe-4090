# Muse Glimmer 1.5 with Unsloth GGUF weights (RTX 4090)

This Compose project serves **Muse Glimmer 1.5 30B** with the
`unsloth/Muse-Glimmer-1.5-30B-GGUF` **UD-Q4_K_XL** quant through llama.cpp.
It uses the CUDA 13 server image, DFlash speculative decoding, Q8_0 KV caches,
and a CPU-offloaded vision projector (`mmproj`) on an NVIDIA RTX 4090 (24 GB).

## Start

```bash
cp .env.example .env
# Edit .env if you want to set HF_TOKEN, CONTEXT_LENGTH, or SLOTS.
docker compose up -d --build
```

The `model-download` service builds a small Python image (`Dockerfile.hf`)
with the Hugging Face `hf` CLI and downloads the model files specified in `.env`
into `./models`. To use an optional Hugging Face token, set `HF_TOKEN=hf_...`
in `.env`. Compose passes `HF_TOKEN` to both services, though this public
repository can also be downloaded without one.

With the defaults in `.env.example`, the downloader fetches these files into
`./models` from `unsloth/Muse-Glimmer-1.5-30B-GGUF`:

- `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (about 15.7 GB)
- `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (about 1.9 GB)
- `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` (about 2.1 GB)

The server starts after the downloads finish and listens on
**http://&lt;this-machine-ip&gt;:8080** (and on localhost).

## Configuration

Variables are read from `.env`, with fallback defaults in `docker-compose.yml`:

| Variable | `.env.example` | Compose default | Purpose |
| --- | --- | --- | --- |
| `HF_TOKEN` | empty | empty | Optional Hugging Face token |
| `REPO` | `unsloth/Muse-Glimmer-1.5-30B-GGUF` | — | Hugging Face repo ID |
| `MODEL` | `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` | — | Target model GGUF |
| `DRAFT` | `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | — | DFlash draft model GGUF |
| `MMPROJ` | `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` | — | Vision projector GGUF |
| `CONTEXT_LENGTH` | `1048576` | `1048576` | Total context length (`-c`), split evenly across `SLOTS` with `--no-kv-unified` (`1048576 / 2 = 524288` per slot) |
| `KV_TYPE` | `q4_1` | `q4_1` | Global full-attention KV cache type (`--cache-type-k/v`) |
| `KV_TYPE_SWA` | `f16` | `f16` | SWA layer KV cache type (`--cache-type-k/v-swa`) |
| `SLOTS` | `2` | `2` | Parallel slots (`--parallel`) |
| `N_DRAFT` | `7` | `7` | DFlash speculative draft tokens (`--spec-draft-n-max`) |

> Note: With `--no-kv-unified`, llama.cpp gives each slot its own fixed KV
> cache of `CONTEXT_LENGTH / SLOTS` tokens (it does not share a unified pool).

### Key server settings

- **Multimodal:** Loads `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` with
  `--no-mmproj-offload` so the vision projector stays off GPU VRAM.
- **Speculative decoding:** DFlash (`--spec-type draft-dflash`) with
  `--spec-draft-n-max 7` and full GPU offload for both target and draft models
  (`-ngl 999 -ngld 999`).
- **KV cache & batching:** Non-unified KV cache (`--no-kv-unified`), splitting
  `-c` (`CONTEXT_LENGTH`) evenly across `SLOTS`, with PR #35154 split KV types
  (`q4_1` on the 13 global layers, `f16` on the 39 SWA layers, `q8_0` on the
  DFlash draft model), Flash Attention (`-fa on`), `--fit off`, `-b 1024`,
  `-ub 1024`, and `shm_size: 32g`.
- **Chat & sampling:** `--jinja` chat templating enabled; defaults set to
  temperature `1.0`, top-p `0.95`, and top-k `64`.
- **RTX 4090 memory tuning:** `.env.example` sets `CONTEXT_LENGTH=1048576`
  and `SLOTS=2` (`524,288` tokens/slot) with `-b 1024 -ub 1024` and
  `UD-IQ4_XS`. On a 24,564 MiB RTX 4090 (24,133 MiB usable), this measured
  `23,528 MiB` used and `605 MiB` free at peak during benchmarking.

## Common commands

```bash
# Follow download/loading and server logs
docker compose logs -f muse-glimmer

# Check container status
docker compose ps

# Check health and API
docker compose exec muse-glimmer curl -f http://localhost:8080/health
docker compose exec muse-glimmer curl -f http://localhost:8080/v1/models

# Stop the server (the downloaded model files remain in ./models)
docker compose down
```

The server is bound to `0.0.0.0` with no API key configured and CORS allowing
all origins. Only expose it to a trusted LAN; add an API key or other access
control before exposing it to untrusted networks.

## Files

- `docker-compose.yml` — download, server, GPU, DFlash, vision, and API configuration
- `Dockerfile.hf` — Python image with the Hugging Face `hf` CLI
- `.env.example` — environment variable template (copy to `.env`)
- `models/` — downloaded GGUF files (created on first run, gitignored)

Model files are fetched from
https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF.
