# Ampere (SM80 / SM86) preview guide

This branch assembles the open NVIDIA Ampere (`SM80` A100/A30 and `SM86` RTX 3090/A6000) pull requests on top of upstream `main` so Ampere users can build `flare`, export runtime cores with `ignition`, and serve models while upstream review continues.

## Preview repositories

All three repositories must be checked out on the `ampere` branch together:

| Repository | Branch | Upstream PRs included |
| --- | --- | --- |
| [`WynnD/hyperflare-inference`](https://github.com/WynnD/hyperflare-inference/tree/ampere) | `ampere` | `NVIDIA/hyperflare-inference#1311` (recipe-declared SM80/SM86 preparation + WDDM queued upload) |
| [`WynnD/flashinfer`](https://github.com/WynnD/flashinfer/tree/ampere) | `ampere` | `local-inference-lab/flashinfer#653`, `#654`, `#660`, `#664`, `#667`, `#700`, `#701`, `#702` |
| [`WynnD/hyperflare-recipes`](https://github.com/WynnD/hyperflare-recipes/tree/ampere) | `ampere` | `local-inference-lab/hyperflare-blackwell-recipes#606`, `#647`, `#650`, `#651` |

## What it is tested on

### End-to-end verified core (export + native `flare run`)

- **Exported GA102 (`sm_86`, TP=1) runtime core:**
  [`WynnD/NemoChonk-Nano-95B-A7B-Preview-exl3-1.78bpw-QAD-FLARE-ga102`](https://huggingface.co/WynnD/NemoChonk-Nano-95B-A7B-Preview-exl3-1.78bpw-QAD-FLARE-ga102)
- **Source EXL3 checkpoint:**
  [`WynnD/NemoChonk-Nano-95B-A7B-Preview-exl3-1.78bpw-QAD`](https://huggingface.co/WynnD/NemoChonk-Nano-95B-A7B-Preview-exl3-1.78bpw-QAD)
- **Hardware and configuration:** Single NVIDIA RTX 3090 (`GA102`, `SM86`, 24 GiB VRAM), `1,048,576` (`1M`) native context, `1,024`-token prefill chunks, `max_concurrency = 2`, `MTP-3` speculative decoding (verification widths `1, 2, 4`), `--language-model-only`, `22.14 GiB` fixed device allocation (`17` CUDA graphs, `469` tuned kernels).

### Qualification status across Ampere paths

| Area | Status | Notes |
| --- | --- | --- |
| `mistral5` EXL3 TP1 (NemoChonk-Nano) | **End-to-end verified on RTX 3090 (`SM86`)** | Exported and served via native `flare run` (see core link above). |
| `b12x` SM8x kernels (EXL3 small-M, SM86 trellis prefill tuning, `cp.async` varlen attention, W8A8/W4A8 INT8 Tensor Core & blended GEMM, GDN/KDA prefill, PLE embedding, W4A16 NVFP4/MXFP4 fused MoE, PCIe P2P kernels) | **Live CUDA unit/parity tested on RTX 3090 (`SM86`)** | Combined 3-repo SM8x test suite executed on `SM86`. |
| `mistral5` EXL3 TP2 / TP4 (128-aligned sharding) | **Single-GPU parity & CPU contract tested; awaiting live multi-GPU test** | Ready for community testing on 2x–4x RTX 3090 / A6000 / A100. |
| `qwen38_dense`, `qwen35_dense`, `qwen35_08b`, `qwen38`, `qwen4_35b` | **Recipe block & CUDA parity tested on RTX 3090 (`SM86`); full checkpoint export not yet run** | NVFP4/MXFP4 MoE experts automatically lower to W4A16 on SM80/SM86. |
| `SM80` (A100 / A30) & Windows WDDM queued upload | **PTX/cubin compile & unit tested; no live SM80/WDDM run yet** | Feedback from SM80 and Windows WDDM testers is welcome. |

## Prerequisites

- **OS:** Linux (`x86_64` or `aarch64`) for core preparation and serving (serving-only Windows builds follow `flare/docs/windows.md`).
- **GPU & Driver:** NVIDIA Ampere (`SM80` or `SM86`) with a driver supporting CUDA 13.x.
- **CUDA Toolkit:** `nvcc` and CUPTI installed (for example under `/usr/local/cuda` or configured via `CUDA_HOME` / `[paths] cuda` in `~/.config/flare/config.toml`).
- **Build tools:** Rust toolchain (`cargo`), [`uv`](https://docs.astral.sh/uv/), and native headers (on Ubuntu):

```sh
sudo apt-get install build-essential cmake ninja-build pkg-config protobuf-compiler libssl-dev python3-dev liburing-dev
```

## 1. Clone and build

Clone all three `ampere` branches into sibling directories:

```sh
mkdir -p flare-ampere && cd flare-ampere
git clone -b ampere https://github.com/WynnD/hyperflare-inference.git flare
git clone -b ampere https://github.com/WynnD/flashinfer.git flashinfer
git clone -b ampere https://github.com/WynnD/hyperflare-recipes.git hyperflare-recipes
```

### Build the native `flare` serving binary

If you only want to serve a pre-exported core (such as the GA102 core above), you only need this step—serving requires no Python or Ignition:

```sh
cd flare
cargo build --release --manifest-path flare-cli/Cargo.toml
./target/release/flare hardware-revision 1
```

On an RTX 3090 / 3090 Ti / A6000, `flare hardware-revision 1` prints `ga102` (on A100 it prints `ga100`).

### Set up the Python `ignition` preparation environment (for exporting cores)

Sync the recipes environment and link it against the sibling `ampere` checkouts of `flashinfer` and `flare` (this also builds `flare-heliopause` from the `ampere` branch):

```sh
cd ../hyperflare-recipes
uv sync --extra test
python3 scripts/dev_env.py link --flashinfer ../flashinfer --flare ../flare
python3 scripts/dev_env.py status
```

Verify that `scripts/dev_env.py status` shows `ignition`, `flare-heliopause`, and `flashinfer-python` pointing at your local `ampere` checkouts. Re-run `python3 scripts/dev_env.py link --flashinfer ../flashinfer --flare ../flare --no-sync` after pulling Rust changes in `flare/heliopause/` or `flare/helios/`.

## 2. Serve the pre-exported GA102 core

```sh
../flare/target/release/flare run \
  WynnD/NemoChonk-Nano-95B-A7B-Preview-exl3-1.78bpw-QAD-FLARE-ga102 \
  --served-model-name nemochonk-nano-1.78bpw-flare \
  --host 127.0.0.1 \
  --port 8000
```

`flare run` downloads the signed core into `~/.cache/flare/cores` (if not already cached), validates the target GPU architecture, and serves an OpenAI-compatible API at `http://127.0.0.1:8000/v1`.

## 3. Export your own Ampere cores

Run `ignition export` from `hyperflare-recipes/`. Inspect any recipe's full flag list offline before exporting:

```sh
.venv/bin/ignition export mistral5 --help
.venv/bin/ignition export qwen38_dense --help
.venv/bin/ignition export qwen38 --help
```

Development exports automatically generate a local signing key if `[publishing]` is not configured in `~/.config/flare/config.toml` and write the exported core under `~/.cache/flare/cores`, printing its `CACHE_ENTRY` path when done.

### Single RTX 3090 (24 GiB) — NemoChonk-Nano EXL3 (TP1)

This matches the tested GA102 core configuration:

```sh
.venv/bin/ignition export \
  WynnD/NemoChonk-Nano-95B-A7B-Preview-exl3-1.78bpw-QAD \
  --gpus 0 \
  --language-model-only \
  --max-concurrency 2 \
  --prefill-chunk-size 1024
```

You can also pass a local checkpoint directory instead of a Hugging Face repository ID.

### Multi-GPU 2x / 4x RTX 3090, A6000, or A100 — NemoChonk-Nano EXL3 (TP2 / TP4)

Multi-GPU EXL3 sharding enforces 128-aligned Hadamard partitions across TP2 and TP4. Pick a checkpoint sized for your aggregate VRAM (for example, `~3.12 bpw` for 2x 24 GiB TP2 or `~4.12 bpw` for 4x 24 GiB TP4):

```sh
# TP2 on GPUs 0 and 1:
.venv/bin/ignition export /path/to/nemochonk-nano-exl3-tp2-checkpoint \
  --gpus 0,1 \
  --language-model-only \
  --max-concurrency 4

# TP4 on GPUs 0, 1, 2, and 3:
.venv/bin/ignition export /path/to/nemochonk-nano-exl3-tp4-checkpoint \
  --gpus 0,1,2,3 \
  --language-model-only \
  --max-concurrency 8
```

To export both TP2 and TP4 into one unified core sharing canonical weight shards, pass `--tp 2,4 --gpus 0,1,2,3`.

### Qwen3.5 / Qwen3.8 Dense (TP1)

```sh
.venv/bin/ignition export qwen3.5-9b \
  --gpus 0 \
  --max-concurrency 4
```

### Qwen3.8 / Qwen4 MoE (NVFP4 — automatic W4A16 lowering on Ampere)

On SM80 and SM86, `qwen38` and `qwen4_35b` automatically lower NVFP4/MXFP4 routed experts to the SM8x W4A16 fused MoE backend:

```sh
.venv/bin/ignition export qwen38 \
  --gpus 0,1 \
  --max-concurrency 4
```

### Serve your newly exported core

Pass the `CACHE_ENTRY` printed at the end of `ignition export` to `flare run`:

```sh
../flare/target/release/flare run <CACHE_ENTRY> --gpus 0
# Or for TP2 / TP4:
../flare/target/release/flare run <CACHE_ENTRY> --gpus 0,1
```

### Helpful export flags on 24 GiB cards

- `--max-concurrency N`: reduces static scratch and KV reservation on 24 GiB GPUs (`2` works well for tight 1.78 bpw single-3090 fits).
- `--prefill-chunk-size 1024`: reduces peak prefill activation scratch compared to the `4096` default.
- `--no-mtp`: omits MTP speculative draft weights and graphs if your checkpoint has no MTP head or you want extra KV headroom.
- `--autotune-effort quick`: shortens first-time kernel tuning on smaller machines.
- `--reuse-weights`: skips re-reading and rehashing unchanged weight blobs when re-exporting graphs for the same checkpoint, TP size, and GPU architecture.
- `.venv/bin/ignition convert <CACHE_ENTRY> --form packed --output model.safetensors`: packs a directory-form core into a single portable `.safetensors` file without a GPU or signing key.

## 4. Current Ampere (SM80 / SM86) constraints

- **Recipe-declared only:** Default `SUPPORTED_CAPABILITIES` remains unchanged (`SM87`, `SM103`, `SM110`, `SM120`, `SM121`). Only recipes that explicitly declare `(8, 0)` / `(8, 6)` in `preparation_capabilities` (`mistral5` EXL3, `qwen38_dense`, `qwen35_dense`, `qwen35_08b`, `qwen38`, `qwen4_35b`) prepare on Ampere.
- **`mistral5` on Ampere:** Restricted to EXL3 checkpoints and automatically resolves to `--language-model-only` (vision encoder disabled).
- **SM120/SM121-only flags rejected on Ampere:** `--native-dense-activations`, `--enable-offload` (3-tier expert offload), `--expert-scale-compression csf`, and `--online-mxfp8` fail closed during validation on SM80/SM86.
- **No native FP8/FP4 Tensor Cores:** FP8 KV caches use software E4M3 conversion on SM80/SM86, and NVFP4/MXFP4 MoE experts run through the SM8x W4A16 fused MoE kernel.
- **Core architecture binding:** Cores are bound to the target GPU architecture (`ga102` for `SM86`, `ga100` for `SM80`). Export on the same architecture family you intend to serve on.

## 5. Troubleshooting

- **CUDA toolkit not found during export:** Set `CUDA_HOME=/usr/local/cuda` or configure `[paths] cuda = "/usr/local/cuda"` in `~/.config/flare/config.toml` so `nvcc` can compile `kv_codec_gpu.cu` and `queued_upload.ptx`.
- **Import or version mismatch after `git pull`:** Run `python3 scripts/dev_env.py status` inside `hyperflare-recipes/`. If `flare-heliopause` is stale, re-run `python3 scripts/dev_env.py link --flashinfer ../flashinfer --flare ../flare --no-sync`.
- **Multi-GPU P2P check:** `flare doctor` inspects visible GPUs, driver versions, and P2P topology before launching a TP2/TP4 core.
