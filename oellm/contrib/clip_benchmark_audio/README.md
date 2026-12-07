# CLIP_benchmark (Audio: MAEB, MSEB, HEAR)

Audio-text and audio representation evaluation for CLAP and CLAP2 dual encoders
via [LAION-AI/CLIP_benchmark](https://github.com/LAION-AI/CLIP_benchmark) (MIT)
and the public Hugging Face dataset
[`laion/clap-benchmark`](https://huggingface.co/datasets/laion/clap-benchmark).

## Why a contrib suite

CLIP_benchmark audio suites evaluate dual-encoder audio/text embeddings through
MTEB (MAEB), MSEB, and heareval probes (HEAR) rather than autoregressive token
generation. Scores match standalone `clip_benchmark eval` identically.

## Task groups

| Group | Tasks | Primary metric |
|---|---|---|
| `clip-benchmark-audio` | All 104 tasks (MAEB + MSEB + HEAR) | Per-suite primary metric |
| `clip-benchmark-maeb` | 30 MAEB tasks | `main_score` (0–1) |
| `clip-benchmark-mseb` | 57 English MSEB tasks | `mAP`, `VMeasure`, `MRR`, `MAP`, `GmeanF1`, `Accuracy` (0–1), `Corpus_Mean_CED` (lower is better) |
| `clip-benchmark-hear` | 17 HEAR tasks | `test_score` (0–1) |
| `clip-benchmark-audio-smoke` | 3 fast tasks (1 MAEB, 1 MSEB, 1 HEAR) | Same per task |

## Data and offline execution

All 57 source splits (28 MAEB, 12 MSEB, 17 HEAR) live in `laion/clap-benchmark`
as `<subset>/<split>/*.tar`. Each task declares `hf_dataset_files` for only its
own split, so `oellm-eval schedule` stages just the requested splits on the
login node into `$HF_HOME/hub`. On compute nodes (`HF_HUB_OFFLINE=1`), splits
are unpacked once into `$HF_HOME/clip_benchmark_audio` (or
`$CLIP_BENCHMARK_CACHE_DIR`) using atomic rename.

## Install

`clip_benchmark[audio]` requires `datasets>=5.0.1,<6`, which conflicts with
`oellm-eval`'s base `datasets<4.0.0` pin. Create a dedicated Python 3.12 virtual
environment for audio evaluations (the same pattern used for `lighteval`):

```bash
uv venv -p 3.12 ~/clip-audio-venv

# Base + MAEB (30 tasks)
uv pip install --python ~/clip-audio-venv/bin/python 'clip_benchmark[audio]>=1.7.0'

# Install oellm-eval dispatcher without downgrading datasets
uv pip install --python ~/clip-audio-venv/bin/python pandas typer rich pyyaml ijson
uv pip install --python ~/clip-audio-venv/bin/python --no-deps git+https://github.com/elliot-project/elliot-cli.git

# Optional: add MSEB (57 tasks) — pinned git commit, not on PyPI
uv pip install --python ~/clip-audio-venv/bin/python 'mseb @ git+https://github.com/google-research/mseb.git@42595cf4fb55a96adfc77ace544fb19d27490a3b'

# Optional: add HEAR (17 tasks) — heareval pins legacy deps, so install --no-deps
uv pip install --python ~/clip-audio-venv/bin/python 'clip_benchmark[hear]>=1.7.0'
uv pip install --python ~/clip-audio-venv/bin/python --no-deps 'heareval==2021.1.3'
```

## Usage

```bash
# Local smoke test (CLAP2)
oellm-eval schedule \
  --local \
  --venv-path /path/to/clip-audio-venv \
  --models laion/clap2-xxs-audioxl-s1B \
  --tasks clip_benchmark_audio_maeb_beijingopera \
  --n-shot 0

# Full MAEB run on cluster
oellm-eval schedule \
  --venv-path /path/to/clip-audio-venv \
  --models laion/clap2-xxs-audioxl-s1B,laion/clap-htsat-unfused \
  --task-groups clip-benchmark-maeb
```

Supported model specs:
- CLAP2 / OpenCLIP NaFlex checkpoints: `laion/clap2-xxs-audioxl-s1B`, local
  checkpoint folders, `hf-hub:...`, or `local-dir:...` (auto-routed to
  `model_type="clap2"`).
- LAION-CLAP HTSAT checkpoints: `laion/clap-htsat-unfused`,
  `laion/clap-htsat-fused`, or `CLAP-HTSAT-...` specs (auto-routed to
  `model_type="clap"`).

## Optional environment variables

- `CLIP_BENCHMARK_CACHE_DIR`: directory for unpacked `laion/clap-benchmark`
  splits (defaults to `$HF_HOME/clip_benchmark_audio`).
- `CLIP_BENCHMARK_AUDIO_BATCH_SIZE`: encoding batch size (default `8`).
- `CLIP_BENCHMARK_AUDIO_NUM_WORKERS`: worker threads for MSEB (default `4`).
- `CLIP_BENCHMARK_AUDIO_SEED`: probe/clustering seed (default `0`).
- `CLIP_BENCHMARK_AUDIO_MODEL_TYPE`: override model backend (`clap2` or `clap`).
- `CLIP_BENCHMARK_AUDIO_WORK_DIR`: persist raw MTEB/MSEB/HEAR task outputs
  instead of using a temporary directory.

Note: `--limit` is logged as a warning and ignored for MAEB, MSEB, and HEAR
because external probe and retrieval evaluators operate on full splits/folds.
Use `clip-benchmark-audio-smoke` for fast end-to-end checks.
