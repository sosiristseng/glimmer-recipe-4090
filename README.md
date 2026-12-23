# Muse Glimmer 1.5 with llama.cpp

This Compose project serves **Muse Glimmer 1.5 30B** with the Unsloth
**UD-Q4_K_XL** GGUF through llama.cpp. It uses the CUDA 13 server image,
DFlash speculative decoding, and Q8_0 KV caches on this machine's NVIDIA GPU
(RTX 4090).

## Start

```bash
docker compose up -d --build
```

The `model-download` service builds a small Python image (`Dockerfile.hf`)
with the Hugging Face `hf` CLI and uses `hf download` for both files. To use an
optional Hugging Face token, copy `.env.example` to `.env` and set
`HF_TOKEN=hf_...`. Compose passes the token only to the downloader; this public
repository can also be downloaded without one.

On the first run, the downloader fetches these files into `./models`:

- `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (about 15.7 GB)
- `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (about 1.9 GB)

The server starts after both downloads finish. It is available on the LAN at
**http://&lt;this-machine-ip&gt;:8001** (and on localhost). The built-in UI is
at the same address; the OpenAI-compatible API is under `/v1`.

The container uses text-only mode: no vision projector is downloaded or
loaded (`--no-mmproj`). DFlash uses the exact Q4_K_M draft file listed above.
Both the target model and draft model use Q8_0 KV caches. Flash Attention and
Jinja chat templating are enabled. The built-in web UI is disabled with
`--no-ui`; use the API instead.

The server uses **2 parallel slots with unified KV caching**
(`--parallel 2 --kv-unified`). Each slot has a **721,664-token context**, with
`--fit off`, rather than relying on automatic fitting (which cannot measure
the DFlash context correctly). Two concurrent requests were tested; about
**817 MiB of VRAM remained free** afterward. Startup logs and `/v1/models`
show the loaded context. Batch size is 2048, ubatch size 512, DFlash uses 15
draft tokens, and both models use full GPU offload (`999` layers). The
recommended sampling defaults are temperature `1.0`, top-p `0.95`, and top-k
`64`.

## Common commands

```bash
# Follow download/loading and server logs
docker compose logs -f muse-glimmer

# Check container status
docker compose ps

# Test the API
docker compose exec muse-glimmer curl -f http://localhost:8080/v1/models

# Stop the server (the downloaded model files remain in ./models)
docker compose down
```

The server is bound to `0.0.0.0` and has no API key configured. Only expose it
to a trusted LAN; add an API key or another access control before exposing it
to untrusted networks.

## Files

- `docker-compose.yml` — download, server, GPU, DFlash, and API configuration
- `Dockerfile.hf` — Python image with the Hugging Face `hf` CLI
- `.env.example` — optional `HF_TOKEN` template (copy to `.env`)
- `models/` — downloaded GGUF files (created on first run)

The model and DFlash files are from
https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF and are Apache-2.0
licensed.
