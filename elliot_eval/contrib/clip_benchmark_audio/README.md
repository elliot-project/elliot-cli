# CLIP_benchmark (Audio: MAEB, MSEB, HEAR)

Audio-text and audio representation evaluation for CLAP and CLAP2 dual encoders
via [LAION-AI/CLIP_benchmark](https://github.com/LAION-AI/CLIP_benchmark) (MIT)
and [`laion/clap-benchmark`](https://huggingface.co/datasets/laion/clap-benchmark).

## Task groups

| Group | Tasks | Primary metric |
|---|---|---|
| `audio-clip-benchmark` | All 104 tasks (MAEB + MSEB + HEAR) | Per-suite primary metric |
| `audio-clip-benchmark-maeb` | 30 MAEB tasks | `main_score` (0–1) |
| `audio-clip-benchmark-mseb` | 57 English MSEB tasks | `mAP`, `VMeasure`, `MRR`, `MAP`, `GmeanF1`, `Accuracy`, `Corpus_Mean_CED` |
| `audio-clip-benchmark-hear` | 17 HEAR tasks | `test_score` (0–1) |
| `audio-clip-benchmark-smoke` | 3 fast tasks (1 MAEB, 1 MSEB, 1 HEAR) | Same per task |

Each task stages its split directory `<subset>/<split>/` of `laion/clap-benchmark`, at the revision CLIP_benchmark
reads, into `$HF_HOME/hub`, plus `roberta-base` (the text model of LAION-CLAP), so compute nodes run offline.

## Install

CLIP_benchmark 1.7.1 reads the audio data from `laion/clap-benchmark` at the revision this plugin pre-downloads
(`CLAP_BENCHMARK_REVISION` in `task.py`), so jobs run offline. Update the version and that revision together.

`clip_benchmark[audio]` needs `datasets>=5` (whereas `elliot-eval` pins `<4`), so
install it as an isolated `uv tool` into your venv's `bin/` (same pattern as
`lighteval` in [docs/VENV.md](../../../docs/VENV.md)):

```bash
# MAEB (30 tasks)
UV_TOOL_DIR=/path/to/.uv-tools UV_TOOL_BIN_DIR=/path/to/.venv/bin \
  uv tool install --python 3.12 'clip_benchmark[audio]==1.7.1'

# Optional: include MSEB (57 tasks)
UV_TOOL_DIR=/path/to/.uv-tools UV_TOOL_BIN_DIR=/path/to/.venv/bin \
  uv tool install --python 3.12 \
    --with 'mseb @ git+https://github.com/google-research/mseb.git@42595cf4fb55a96adfc77ace544fb19d27490a3b' \
    'clip_benchmark[audio]==1.7.1'

# Optional: add HEAR (17 tasks) into that same tool env
uv pip install --python /path/to/.uv-tools/clip-benchmark/bin/python 'clip_benchmark[hear]==1.7.1'
uv pip install --python /path/to/.uv-tools/clip-benchmark/bin/python --no-deps 'heareval==2021.1.3'
```

MAEB decodes audio with `torchcodec`, which needs the FFmpeg shared libraries (versions 4 to 9) at run time. Where the
system has none (e.g. JUPITER), install them into a small conda environment and put them on the library path before
scheduling (the jobs inherit it):

```bash
conda create -y -p /path/to/ffmpeg -c conda-forge ffmpeg
export LD_LIBRARY_PATH=/path/to/ffmpeg/lib:$LD_LIBRARY_PATH
```

## Usage

```bash
# Local smoke test
elliot-eval schedule --local --venv-path /path/to/.venv \
  --models laion/clap2-xxs-audioxl-s1B \
  --tasks clip_benchmark_audio_maeb_beijingopera --n-shot 0

# Cluster run
elliot-eval schedule --venv-path /path/to/.venv \
  --models laion/clap2-xxs-audioxl-s1B,laion/clap-htsat-unfused \
  --task-groups audio-clip-benchmark-maeb
```

Optional env vars: `CLIP_BENCHMARK_BIN`, `CLIP_BENCHMARK_CACHE_DIR`,
`CLIP_BENCHMARK_AUDIO_BATCH_SIZE` (`8`), `CLIP_BENCHMARK_AUDIO_NUM_WORKERS` (`4`),
`CLIP_BENCHMARK_AUDIO_SEED` (`0`). `--limit` is ignored because MTEB/MSEB/HEAR
evaluate full splits/folds.
