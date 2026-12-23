# Muse Glimmer 1.5 with llama.cpp (RTX 4090)

This Compose project serves **Muse Glimmer 1.5 30B** with the
`ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` **IQ3_S** quant through
llama.cpp. It uses the CUDA 13 server image, DFlash speculative decoding, Q8_0
KV caches, and a CPU-offloaded vision projector (`mmproj`) on an NVIDIA RTX
4090 (24 GB).

## Start

```bash
cp .env.example .env
# Edit .env if you want to set HF_TOKEN, KV_POOL, CONTEXT, or SLOTS.
docker compose up -d --build
```

The `model-download` service builds a small Python image (`Dockerfile.hf`)
with the Hugging Face `hf` CLI and downloads the model files specified in `.env`
into `./models`. To use an optional Hugging Face token, set `HF_TOKEN=hf_...`
in `.env`. Compose passes `HF_TOKEN` to both services, though this public
repository can also be downloaded without one.

With the defaults in `.env.example`, the downloader fetches these files into
`./models` from `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF`:

- `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf` (about 13.4 GB)
- `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` (about 1.9 GB)
- `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` (about 2.1 GB)

The server starts after the downloads finish and listens on
**http://&lt;this-machine-ip&gt;:8080** (and on localhost). The built-in web UI
is disabled with `--no-ui`; use the OpenAI-compatible API under `/v1` (model
alias: `muse-glimmer-1.5`).

## Configuration

Variables are read from `.env`, with fallback defaults in `docker-compose.yml`:

| Variable | `.env.example` | Compose default | Purpose |
| --- | --- | --- | --- |
| `HF_TOKEN` | empty | empty | Optional Hugging Face token |
| `REPO` | `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` | — | Hugging Face repo ID |
| `MODEL` | `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf` | — | Target model GGUF |
| `DRAFT` | `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` | — | DFlash draft model GGUF |
| `MMPROJ` | `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` | — | Vision projector GGUF |
| `KV_POOL` | `1048576` | `524288` | Shared unified KV cache pool (`-c`) |
| `CONTEXT` | `393216` | `524288` | Per-slot context cap (`--kv-unified-per-slot`) |
| `SLOTS` | `4` | `2` | Parallel slots (`--parallel`) |

> Note: Set `KV_POOL` at least as large as `CONTEXT` if you want a slot to use
> the full `CONTEXT` value; otherwise it is bounded by `-c` (`KV_POOL`).

### Key server settings

- **Multimodal:** Loads `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` with
  `--no-mmproj-offload` so the vision projector stays off GPU VRAM.
- **Speculative decoding:** DFlash (`--spec-type draft-dflash`) with
  `--spec-draft-n-max 15` and full GPU offload for both target and draft models
  (`-ngl 999 -ngld 999`).
- **KV cache & batching:** Unified KV cache (`--kv-unified`) with Q8_0 K/V
  caches on both target and draft models, Flash Attention (`-fa on`),
  `--fit off`, `-b 2048`, `-ub 512`, and `shm_size: 32g`.
- **Chat & sampling:** `--jinja` chat templating enabled; defaults set to
  temperature `1.0`, top-p `0.95`, and top-k `64`.
- **4-slot RTX 4090 tuning:** `.env.example` sets `KV_POOL=1048576`
  (matching the model's training context limit), `CONTEXT=393216`, and
  `SLOTS=4`. A slightly larger pool (`KV_POOL=1152000`, `CONTEXT=393216`,
  `SLOTS=4`) was also observed running at `23,538 MiB` used (~`595 MiB` free)
  on a 24 GB RTX 4090, though startup logs warn when `KV_POOL` exceeds
  `1048576`.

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
https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF.
